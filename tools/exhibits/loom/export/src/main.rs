//! loom-export <model.gguf> <prompt> [n] > loom.json
//!
//! Greedy generation through Loom's engine (the same calls its CLI makes), with
//! attention capture on. For every generated token it records how sharply each
//! of the model's heads attends -- the peak of the head's distribution, rescaled
//! against uniform exactly as Loom's browser heatmap does -- and how long the
//! step took.
use std::sync::OnceLock;
use std::time::Instant;

use nano_infer_core::model::{KvCache, Model, ModelWeights, Workspace};
use nano_infer_core::ops::RopeKind;
use nano_infer_core::sample::{Sampler, SamplerConfig};
use nano_infer_core::tokenizer::{apply_chat_template, ChatMessage, EncodeOptions, Tokenizer};
use nano_infer_core::Gguf;

static START: OnceLock<Instant> = OnceLock::new();
fn now_ms() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}

fn esc(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).ok_or("usage: loom-export <model.gguf> <prompt> [n]")?;
    let prompt = args.get(2).ok_or("usage: loom-export <model.gguf> <prompt> [n]")?;
    let n_gen: usize = args.get(3).map(|s| s.parse().unwrap_or(48)).unwrap_or(48);

    let bytes = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
    let g = Gguf::parse(&bytes).map_err(|e| e.to_string())?;
    let cfg = g.config().map_err(|e| e.to_string())?;
    let tk = Tokenizer::from_gguf(&g).map_err(|e| e.to_string())?;
    let weights = ModelWeights::from_gguf(&g).map_err(|e| e.to_string())?;

    let input = apply_chat_template(&[ChatMessage::user(prompt)], true);
    let tokens = tk.encode(&input, EncodeOptions { parse_special: true, add_bos: false });
    let max_seq = (tokens.len() + n_gen + 8).next_power_of_two().max(64);
    let mut model = Model::new(weights, max_seq, RopeKind::SplitHalf);
    let mut ws = Workspace::new(&cfg, max_seq);
    ws.set_clock(now_ms);
    let mut cache = KvCache::new(&cfg, max_seq);

    let t0 = Instant::now();
    model.prefill(&tokens, &mut ws, &mut cache).map_err(|e| e.to_string())?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    ws.set_capture_attention(true);

    let mut sampler = Sampler::new(SamplerConfig::default(), cfg.vocab_size);
    for &t in &tokens {
        sampler.accept(t);
    }
    let (layers, heads) = (cfg.block_count, cfg.head_count);
    let mut steps = Vec::new();
    let mut next = sampler.sample(model.logits(&ws));
    for _ in 0..n_gen {
        if Some(next) == cfg.eos_token_id || cache.len() >= max_seq {
            break;
        }
        sampler.accept(next);
        let t = Instant::now();
        model.forward_token(next, cache.len(), &mut ws, &mut cache, None).map_err(|e| e.to_string())?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let len = cache.len();
        let all = ws.attention_all();
        let mut focus = Vec::with_capacity(layers * heads);
        for l in 0..layers {
            for h in 0..heads {
                let base = (l * heads + h) * max_seq;
                let peak = all[base..base + len].iter().cloned().fold(0f32, f32::max) as f64;
                let u = 1.0 / len as f64;
                focus.push(if len > 1 { ((peak - u) / (1.0 - u)).max(0.0) } else { 1.0 });
            }
        }
        let timing = ws.timings();
        steps.push((next, tk.decode(&[next], true), ms, timing.matmul_ms, timing.attention_ms, focus));
        next = sampler.sample(model.logits(&ws));
    }

    let mut out = String::new();
    out.push_str(&format!(
        "{{\"model\":\"{} · {} layers · {} heads · vocab {}\",\"layers\":{},\"heads\":{},\"prompt\":\"{}\",\"prompt_tokens\":{},\"prefill_ms\":{:.1},\"steps\":[",
        esc(&cfg.architecture), layers, heads, cfg.vocab_size, layers, heads, esc(prompt), tokens.len(), prefill_ms
    ));
    for (i, (id, text, ms, mm, at, focus)) in steps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let f: Vec<String> = focus.iter().map(|v| format!("{v:.3}")).collect();
        out.push_str(&format!(
            "{{\"id\":{id},\"text\":\"{}\",\"ms\":{ms:.2},\"matmul_ms\":{mm:.2},\"attention_ms\":{at:.2},\"focus\":[{}]}}",
            esc(text),
            f.join(",")
        ));
    }
    out.push_str("]}");
    println!("{out}");
    Ok(())
}
