//! Single-threaded Rust port of `plan()` in sim/mppi_attitude.py (same model, cost and update).
//!
//!   mppi_rs bench <params.txt> [n_plans]   time n plans (own RNG), print JSON
//!   mppi_rs check <case.txt>               run one plan on given noise, print u0 and U_next
//!
//! params.txt / case.txt: whitespace separated f64. Params (16): J1 J2 J3 TAU HMAX IW C B UMAX
//! SIGMA LAM W_ATT W_TERM W_RATE W_U W_H SIGNED(0/1)  [17 values].
//! case.txt: params, then q0(4) w0(3) h0(3) goal(4) U(H*3) eps(K*H*3).

use std::time::Instant;

const K: usize = 1024;
const H: usize = 30;
const NSUB: usize = 4;
const DT: f64 = 0.1;

#[derive(Clone, Copy)]
struct Prm {
    j: [f64; 3],
    tau: f64,
    hmax: f64,
    iw: f64,
    c: f64,
    b: f64,
    umax: f64,
    sigma: f64,
    lam: f64,
    w_att: f64,
    w_term: f64,
    w_rate: f64,
    w_u: f64,
    w_h: f64,
    signed: bool,
}

fn parse_prm(v: &[f64]) -> Prm {
    Prm {
        j: [v[0], v[1], v[2]],
        tau: v[3],
        hmax: v[4],
        iw: v[5],
        c: v[6],
        b: v[7],
        umax: v[8],
        sigma: v[9],
        lam: v[10],
        w_att: v[11],
        w_term: v[12],
        w_rate: v[13],
        w_u: v[14],
        w_h: v[15],
        signed: v[16] != 0.0,
    }
}

#[inline]
fn sgn(x: f64) -> f64 {
    // jnp.sign: 0 -> 0
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
fn qmul(a: &[f64; 4], b: &[f64; 4]) -> [f64; 4] {
    let (ax, ay, az, aw) = (a[0], a[1], a[2], a[3]);
    let (bx, by, bz, bw) = (b[0], b[1], b[2], b[3]);
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

#[inline]
fn wheel(p: &Prm, h: f64, u: f64, dt: f64) -> (f64, f64) {
    let speed = if p.signed { h } else { h.abs() } / p.iw;
    let mut tau = u - p.c * sgn(speed) - p.b * speed;
    if (h + tau * dt).abs() >= p.hmax {
        tau = 0.0;
    }
    tau = tau.clamp(-p.tau, p.tau);
    (tau, h + tau * dt)
}

#[inline]
fn step(p: &Prm, q: &mut [f64; 4], w: &mut [f64; 3], h: &mut [f64; 3], u: &[f64; 3], dt: f64) -> [f64; 3] {
    let mut tau = [0.0; 3];
    for i in 0..3 {
        let (t, hn) = wheel(p, h[i], u[i], dt);
        tau[i] = t;
        h[i] = hn;
    }
    let jw = [w[0] * p.j[0], w[1] * p.j[1], w[2] * p.j[2]];
    let cr = [w[1] * jw[2] - w[2] * jw[1], w[2] * jw[0] - w[0] * jw[2], w[0] * jw[1] - w[1] * jw[0]];
    for i in 0..3 {
        w[i] += dt * (tau[i] - cr[i]) / p.j[i];
    }
    let half = [0.5 * dt * w[0], 0.5 * dt * w[1], 0.5 * dt * w[2]];
    let n = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
    let s = if n > 1e-12 { n.sin() / n.max(1e-12) } else { 1.0 };
    let dq = [s * half[0], s * half[1], s * half[2], n.cos()];
    let qn = qmul(q, &dq);
    let norm = (qn[0] * qn[0] + qn[1] * qn[1] + qn[2] * qn[2] + qn[3] * qn[3]).sqrt();
    for i in 0..4 {
        q[i] = qn[i] / norm;
    }
    tau
}

#[inline]
fn reward(p: &Prm, q: &[f64; 4], w: &[f64; 3], u: &[f64; 3], h: &[f64; 3], goal: &[f64; 4]) -> f64 {
    let qi = [-q[0], -q[1], -q[2], q[3]];
    let e = qmul(&qi, goal);
    let att = 4.0 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    let rate = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let mut hh = 0.0;
    for i in 0..3 {
        let r = h[i] / p.hmax;
        hh += r * r * r * r;
    }
    -(p.w_att * att + p.w_rate * rate + p.w_u * uu + p.w_h * hh)
}

/// One MPPI plan. eps: K*H*3 standard-normal-times-sigma noise (sample 0 is forced to zero).
/// Returns u0 and updates `u_nom` in place to the shifted sequence.
fn plan(p: &Prm, q0: &[f64; 4], w0: &[f64; 3], h0: &[f64; 3], goal: &[f64; 4], u_nom: &mut [f64], eps: &mut [f64], rbuf: &mut [f64]) -> [f64; 3] {
    for x in eps[0..H * 3].iter_mut() {
        *x = 0.0;
    }
    // clip and effective perturbation
    for k in 0..K {
        for t in 0..H * 3 {
            let a = (u_nom[t] + eps[k * H * 3 + t]).clamp(-p.umax, p.umax);
            eps[k * H * 3 + t] = a - u_nom[t];
        }
    }
    for k in 0..K {
        let (mut q, mut w, mut h) = (*q0, *w0, *h0);
        let mut r = 0.0;
        for t in 0..H {
            let base = k * H * 3 + t * 3;
            let a = [u_nom[t * 3] + eps[base], u_nom[t * 3 + 1] + eps[base + 1], u_nom[t * 3 + 2] + eps[base + 2]];
            let mut ts = [0.0; 3];
            for _ in 0..NSUB {
                let tau = step(p, &mut q, &mut w, &mut h, &a, DT / NSUB as f64);
                for i in 0..3 {
                    ts[i] += tau[i] / NSUB as f64;
                }
            }
            r += reward(p, &q, &w, &ts, &h, goal);
        }
        r += p.w_term * reward(p, &q, &w, &[0.0; 3], &h, goal);
        rbuf[k] = if r.is_finite() { r } else { -1e9 };
    }
    let rmax = rbuf.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut z = 0.0;
    for k in 0..K {
        rbuf[k] = ((rbuf[k] - rmax) / p.lam).exp();
        z += rbuf[k];
    }
    let mut du = vec![0.0; H * 3];
    for k in 0..K {
        let wk = rbuf[k] / z;
        if wk == 0.0 {
            continue;
        }
        for t in 0..H * 3 {
            du[t] += wk * eps[k * H * 3 + t];
        }
    }
    let mut un = vec![0.0; H * 3];
    for t in 0..H * 3 {
        un[t] = (u_nom[t] + du[t]).clamp(-p.umax, p.umax);
    }
    let u0 = [un[0], un[1], un[2]];
    for t in 0..(H - 1) * 3 {
        u_nom[t] = un[t + 3];
    }
    for t in (H - 1) * 3..H * 3 {
        u_nom[t] = 0.0;
    }
    u0
}

/// xoshiro256+ with Box-Muller, enough for sampling noise in a benchmark.
struct Rng(u64, u64, u64, u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let r = self.0.wrapping_add(self.3);
        let t = self.1 << 17;
        self.2 ^= self.0;
        self.3 ^= self.1;
        self.1 ^= self.2;
        self.0 ^= self.3;
        self.2 ^= t;
        self.3 = self.3.rotate_left(45);
        r
    }
    fn unif(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }
    fn fill_normal(&mut self, out: &mut [f64], sigma: f64) {
        let mut i = 0;
        while i + 1 < out.len() {
            let (u1, u2) = (self.unif(), self.unif());
            let r = (-2.0 * u1.ln()).sqrt() * sigma;
            let th = 2.0 * std::f64::consts::PI * u2;
            out[i] = r * th.cos();
            out[i + 1] = r * th.sin();
            i += 2;
        }
        if i < out.len() {
            out[i] = (-2.0 * self.unif().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.unif()).cos() * sigma;
        }
    }
}

fn read_nums(path: &str) -> Vec<f64> {
    std::fs::read_to_string(path)
        .expect("read")
        .split_whitespace()
        .map(|s| s.parse::<f64>().expect("number"))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let mut eps = vec![0.0; K * H * 3];
    let mut rbuf = vec![0.0; K];
    match mode {
        "check" => {
            let v = read_nums(&args[2]);
            let p = parse_prm(&v[0..17]);
            let mut o = 17;
            let mut take = |n: usize| {
                let s = v[o..o + n].to_vec();
                o += n;
                s
            };
            let q0: [f64; 4] = take(4).try_into().unwrap();
            let w0: [f64; 3] = take(3).try_into().unwrap();
            let h0: [f64; 3] = take(3).try_into().unwrap();
            let goal: [f64; 4] = take(4).try_into().unwrap();
            let mut u = take(H * 3);
            eps.copy_from_slice(&take(K * H * 3));
            let u0 = plan(&p, &q0, &w0, &h0, &goal, &mut u, &mut eps, &mut rbuf);
            let s: Vec<String> = u0.iter().chain(u.iter()).map(|x| format!("{:.17e}", x)).collect();
            println!("{}", s.join(" "));
        }
        "bench" => {
            let v = read_nums(&args[2]);
            let p = parse_prm(&v[0..17]);
            let n: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(500);
            let mut rng = Rng(0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x2545F4914F6CDD1D);
            let q0 = [0.186517, -0.195973, 0.950047, 0.155616];
            let goal = [0.0, 0.0, 0.0, 1.0];
            let (w0, h0) = ([0.01, -0.02, 0.005], [0.002, -0.001, 0.0005]);
            let mut u = vec![0.0; H * 3];
            let mut times = Vec::with_capacity(n);
            let mut sink = 0.0;
            for i in 0..n + 20 {
                let t0 = Instant::now();
                rng.fill_normal(&mut eps, p.sigma);
                let u0 = plan(&p, &q0, &w0, &h0, &goal, &mut u, &mut eps, &mut rbuf);
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                sink += u0[0];
                if i >= 20 {
                    times.push(dt);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            let pct = |q: f64| times[((times.len() - 1) as f64 * q).round() as usize];
            println!(
                "{{\"impl\":\"rust\",\"K\":{},\"H\":{},\"nsub\":{},\"n_plans\":{},\"plan_us_mean\":{:.1},\"plan_us_median\":{:.1},\"plan_us_p99\":{:.1},\"plan_us_max\":{:.1},\"sink\":{:.3e}}}",
                K, H, NSUB, n, mean, pct(0.5), pct(0.99), times[times.len() - 1], sink
            );
        }
        _ => {
            eprintln!("usage: mppi_rs bench <params.txt> [n] | check <case.txt>");
            std::process::exit(2);
        }
    }
}
