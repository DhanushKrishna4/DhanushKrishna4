//! escapement-export [seed] > escapement.json
//!
//! Five nodes under Escapement's deterministic simulator, with its safety
//! checkers on after every event. A client writes steadily. Then the leader and
//! one follower are cut off from the other three; both sides keep taking
//! writes; the cut heals. The logs of all five nodes are recorded before the
//! cut, at the end of the split and after the heal, along with a timeline of
//! every node's role and term.
use kvstore::KvCommand;
use raft::Role;
use sim::{check, Cluster, SimConfig};

fn role(r: Role) -> &'static str {
    match r {
        Role::Leader => "leader",
        Role::Candidate => "candidate",
        Role::Follower => "follower",
    }
}

fn snapshot(sim: &Cluster, label: &str) -> String {
    let mut nodes = Vec::new();
    for id in sim.node_ids() {
        let n = sim.node(id);
        let log = n.log();
        let mut entries = Vec::new();
        let mut i = log.first_index().max(1);
        while i <= log.last_index() {
            if let Some(t) = log.term_at(i) {
                entries.push(format!("{t}"));
            }
            i += 1;
        }
        nodes.push(format!(
            "{{\"id\":{id},\"role\":\"{}\",\"term\":{},\"commit\":{},\"terms\":[{}]}}",
            role(n.role()), n.current_term(), n.commit_index(), entries.join(",")
        ));
    }
    format!("{{\"label\":\"{label}\",\"tick\":{},\"nodes\":[{}]}}", sim.now(), nodes.join(","))
}

/// Run `ticks` of simulated time, writing to every node that believes it leads
/// and sometimes reading back, and sampling roles and terms as it goes.
fn traffic(sim: &mut Cluster, ticks: u64, seq: &mut u64, timeline: &mut Vec<String>) {
    let end = sim.now() + ticks;
    let mut next_sample = sim.now();
    while sim.now() < end {
        if !sim.step_once() {
            break;
        }
        if sim.events_processed() % 48 == 0 {
            let leaders: Vec<_> = sim.node_ids().into_iter().filter(|&id| sim.node(id).role() == Role::Leader).collect();
            for (k, id) in leaders.into_iter().enumerate() {
                let cmd = if *seq % 5 == 4 {
                    KvCommand::Get { key: format!("k{}", *seq % 8) }
                } else {
                    KvCommand::Put { key: format!("k{}", *seq % 8), value: format!("v{seq}") }
                };
                sim.submit(id, 1 + k as u32, *seq, cmd);
                *seq += 1;
            }
        }
        if sim.now() >= next_sample {
            let row: Vec<String> = sim
                .node_ids()
                .into_iter()
                .map(|id| {
                    let n = sim.node(id);
                    format!("[\"{}\",{}]", role(n.role()), n.current_term())
                })
                .collect();
            timeline.push(format!("{{\"tick\":{},\"nodes\":[{}]}}", sim.now(), row.join(",")));
            next_sample += 20;
        }
    }
}

fn main() {
    let seed: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(7);
    let mut sim = Cluster::new(SimConfig { seed, nodes: 5, ..SimConfig::default() });
    let mut timeline = Vec::new();
    let mut seq = 0u64;
    let first = sim.run_until_leader(5_000).expect("no leader");
    traffic(&mut sim, 900, &mut seq, &mut timeline);
    let before = snapshot(&sim, "before");

    // The leader and the next node over, cut off from the other three.
    let ids = sim.node_ids();
    let leader = sim.leader().unwrap_or(first);
    let pos = ids.iter().position(|&i| i == leader).unwrap();
    let minority = vec![leader, ids[(pos + 1) % ids.len()]];
    let majority: Vec<_> = ids.iter().copied().filter(|i| !minority.contains(i)).collect();
    let cut_at = sim.now();
    sim.partition(&minority, &majority);
    traffic(&mut sim, 1_400, &mut seq, &mut timeline);
    let split = snapshot(&sim, "split");
    let heal_at = sim.now();
    sim.heal();
    traffic(&mut sim, 900, &mut seq, &mut timeline);
    let after = snapshot(&sim, "after");

    let verdict = check(sim.history());
    println!(
        "{{\"seed\":{seed},\"minority\":{:?},\"majority\":{:?},\"cut_at\":{cut_at},\"heal_at\":{heal_at},\"end\":{},\
\"events\":{},\"invariant_checks\":{},\"violations\":{},\"operations\":{},\"completed\":{},\"linearizable\":{},\
\"snapshots\":[{before},{split},{after}],\"timeline\":[{}]}}",
        minority,
        majority,
        sim.now(),
        sim.events_processed(),
        sim.checker().checks(),
        sim.violations().len(),
        sim.history().len(),
        sim.history().completed(),
        verdict.is_linearizable(),
        timeline.join(",")
    );
}
