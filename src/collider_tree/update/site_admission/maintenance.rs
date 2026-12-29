//! One cross-frame slot per physical tree, including during retirement.
//! Keep ownership until delivery even for obsolete jobs. Dropping a task
//! would request cancellation, but wouldn't prove its scratch was freed.
use super::*;
use crate::collider_tree::{MovedProxyList, optimization::optimize_tree_in_place};
use bevy::tasks::{AsyncComputeTaskPool, Task, futures::check_ready};

// StableVec reuses holes before extending the high water mark. Bound
// the next ID at admission, then check native retained tables at preflight.
pub(super) const CAPACITY: usize = 8192;
#[cfg(test)]
pub(super) const SLOTS: usize = 16;

// Conservative visible capacity envelope per owned snapshot/result. Allow
// twice the logical size for Vec growth: BVH + two PLOC node buffers,
// parents + three primitive tables, dense/sparse moves, Mortons and flags.
// The transient candidate leaf list has at most SLOTS u32s in addition.
#[cfg(test)]
pub(super) const BUFFER_LIMIT: usize = 2
    * SLOTS
    * (6 * size_of::<obvhs::bvh2::node::Bvh2Node>()
        + 6 * size_of::<u32>()
        + size_of::<ProxyId>()
        + size_of::<[u128; 2]>()
        + 2 * size_of::<bool>());

pub(super) fn supported(
    trees: &ColliderTrees,
    limit: usize,
    #[cfg(test)] checks: Option<&routing::Lookups>,
) -> bool {
    trees.iter_trees().all(|t| {
        let b = &t.bvh;
        t.proxies.len() <= limit
            && t.proxies.iter().all(|(id, _)| {
                #[cfg(test)]
                if let Some(c) = checks {
                    c.leaves.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                }
                id < limit
                    && b.primitives_to_nodes
                        .get(id)
                        .and_then(|&node| b.nodes.get(node as usize))
                        .is_some_and(|n| {
                            n.is_leaf()
                                && b.primitive_indices.get(n.first_index as usize)
                                    == Some(&(id as u32))
                        })
            })
            && b.nodes.len() < 2 * limit
            && b.parents.len() < 2 * limit
            && b.primitive_indices.len() <= limit
            && b.primitives_to_nodes.len() <= limit
            && b.primitive_indices_freelist.len() <= limit
    })
}

pub(super) fn check_settings(settings: &ColliderTreeOptimization) {
    assert!(
        cfg!(all(
            feature = "parallel",
            not(target_arch = "wasm32"),
            not(target_os = "unknown")
        )) && settings.use_compute_task
            && !settings.optimize_in_place
            && match settings.optimization_mode {
                TreeOptimizationMode::Adaptive {
                    reinsert_threshold,
                    partial_rebuild_threshold,
                } =>
                    (0.0..=1.0).contains(&reinsert_threshold)
                        && (reinsert_threshold..=1.0).contains(&partial_rebuild_threshold),
                _ => true,
            },
        "site maintenance requires native asynchronous snapshots"
    );
}

pub(in crate::collider_tree) fn register(app: &mut App) -> bool {
    if !app.world().contains_resource::<Sites>() {
        return false;
    }
    app.init_resource::<Jobs>().add_systems(
        PhysicsSchedule,
        (
            begin.in_set(ColliderTreeSystems::BeginOptimize),
            finish.in_set(ColliderTreeSystems::EndOptimize),
        ),
    );
    true
}

#[derive(Default)]
pub(super) struct Input {
    pub revision: u64,
    // Collection clears its own two lists. This union survives that clear
    // and rejection, and is pruned by withdrawal before IDs can be reused.
    pub dirty: MovedProxyList,
}

impl Input {
    pub fn invalidate(&mut self) {
        // MAX is a terminal, non-publishable revision. Withdrawals are
        // still possible so the occupancy can be retired.
        self.revision = self.revision.saturating_add(1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Ticket {
    pub site: Site,
    pub kind: Kind,
    pub revision: u64,
    pub mode: TreeOptimizationMode,
}

pub(super) struct Job {
    pub ticket: Ticket,
    pub task: Task<ColliderTree>,
}

#[derive(Resource, Default)]
pub(super) struct Jobs {
    pub slots: [[Option<Job>; 4]; 2],
    #[cfg(test)]
    pub issued: usize,
    #[cfg(test)]
    pub installed: usize,
    #[cfg(test)]
    pub rejected: usize,
    #[cfg(test)]
    pub peak: usize,
    #[cfg(test)]
    pub peak_bytes: usize,
    // Sum of accessible buffer capacities on outputs polled this pass.
    #[cfg(test)]
    pub delivered_bytes: usize,
    // Test delivery gate. Workers remain free to finish.
    #[cfg(test)]
    pub hold: bool,
}

#[cfg(test)]
impl Jobs {
    pub fn count(&self) -> usize {
        self.slots.iter().flatten().flatten().count()
    }
}

// Accessible retained buffers only. The backend's private reinsertion
// vectors and executor storage are opaque. Each job starts with fresh
// scratch, never a clone of a previously grown workspace.
#[cfg(test)]
pub(super) fn bytes(t: &ColliderTree) -> usize {
    fn storage<T>(v: &Vec<T>) -> usize {
        v.capacity() * size_of::<T>()
    }
    let b = &t.bvh;
    let p = &t.workspace.ploc_builder;
    storage(&b.nodes)
        + storage(&b.parents)
        + storage(&b.primitive_indices)
        + storage(&b.primitive_indices_freelist)
        + storage(&b.primitives_to_nodes)
        + storage(&p.current_nodes)
        + storage(&p.next_nodes)
        + storage(&p.mortons)
        + storage(&t.workspace.temp_flags)
        + t.moved_proxies.retained_bytes()
}

fn begin(
    mut sites: ResMut<Sites>,
    mut jobs: ResMut<Jobs>,
    settings: Res<ColliderTreeOptimization>,
) {
    check_settings(&settings);
    for (i, space) in sites.spaces.iter_mut().enumerate() {
        let Some(site) = space.id else { continue };
        for kind in Kind::ALL {
            let k = kind as usize;
            let tree = space.trees.tree_for_type(kind);
            let input = &mut space.inputs[k];
            for &id in tree.moved_proxies.iter() {
                input.dirty.push(id);
            }
            if input.revision == u64::MAX || jobs.slots[i][k].is_some() || tree.proxies.is_empty() {
                continue;
            }
            let ratio = input.dirty.len() as f32 / tree.proxies.len() as f32;
            let mode = settings.optimization_mode.resolve(ratio);
            if ratio == 0. && mode != TreeOptimizationMode::FullRebuild {
                continue;
            }
            let ticket = Ticket {
                site,
                kind,
                revision: input.revision,
                mode,
            };
            let mut snapshot = ColliderTree {
                bvh: tree.bvh.clone(),
                moved_proxies: input.dirty.clone(),
                ..default()
            };
            #[cfg(test)]
            {
                jobs.peak_bytes = jobs.peak_bytes.max(bytes(&snapshot));
                assert!(jobs.peak_bytes <= BUFFER_LIMIT * (CAPACITY / SLOTS));
            }
            let task = AsyncComputeTaskPool::get().spawn(async move {
                optimize_tree_in_place(&mut snapshot, mode);
                #[cfg(test)]
                assert!(bytes(&snapshot) <= BUFFER_LIMIT * (CAPACITY / SLOTS));
                snapshot
            });
            jobs.slots[i][k] = Some(Job { ticket, task });
            #[cfg(test)]
            {
                jobs.issued += 1;
                jobs.peak = jobs.peak.max(jobs.count());
            }
        }
    }
}

fn finish(mut sites: ResMut<Sites>, mut jobs: ResMut<Jobs>) {
    #[cfg(test)]
    {
        jobs.delivered_bytes = 0;
        if jobs.hold {
            return;
        }
    }
    for (i, space) in sites.spaces.iter_mut().enumerate() {
        for kind in Kind::ALL {
            let k = kind as usize;
            let slot = &mut jobs.slots[i][k];
            let Some(job) = slot else { continue };
            let ticket = job.ticket;
            let Some(output) = check_ready(&mut job.task) else {
                continue;
            };
            *slot = None;
            #[cfg(test)]
            {
                assert!(output.proxies.is_empty());
                let retained = bytes(&output);
                jobs.delivered_bytes += retained;
                jobs.peak_bytes = jobs.peak_bytes.max(retained);
            }
            let input = &mut space.inputs[k];
            if Some(ticket.site) != space.id
                || ticket.kind != kind
                || input.revision != ticket.revision
                || *output.moved_proxies != *input.dirty
            {
                #[cfg(test)]
                {
                    jobs.rejected += 1;
                }
                continue;
            }
            let tree = space.trees.tree_for_type_mut(kind);
            tree.bvh = output.bvh;
            tree.workspace = output.workspace;
            input.dirty.clear();
            #[cfg(test)]
            {
                jobs.installed += 1;
            }
        }
    }
}
