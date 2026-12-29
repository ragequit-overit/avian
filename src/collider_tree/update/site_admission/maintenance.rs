//! One cross-frame slot per physical tree, including during retirement.
//! Keep ownership until delivery even for obsolete jobs. Dropping a task
//! would request cancellation, but wouldn't prove its scratch was freed.
use super::*;
use crate::collider_tree::{MovedProxyList, optimization::optimize_tree_in_place};
use bevy::tasks::{AsyncComputeTaskPool, Task, futures::check_ready};

// The closed fixture allows 16 slots per tree, including holes. A binary
// tree with one primitive per leaf needs at most 31 nodes and parents.
pub(super) const SLOTS: usize = 16;

// Conservative visible capacity envelope per owned snapshot/result. Allow
// twice the logical size for Vec growth: BVH + two PLOC node buffers,
// parents + three primitive tables, dense/sparse moves, Mortons and flags.
// The transient candidate leaf list has at most SLOTS u32s in addition.
pub(super) const BUFFER_LIMIT: usize = 2
    * SLOTS
    * (6 * size_of::<obvhs::bvh2::node::Bvh2Node>()
        + 6 * size_of::<u32>()
        + size_of::<ProxyId>()
        + size_of::<[u128; 2]>()
        + 2 * size_of::<bool>());

pub(super) fn supported(trees: &ColliderTrees) -> bool {
    trees.iter_trees().all(|t| {
        let b = &t.bvh;
        t.proxies.len() <= SLOTS
            && t.proxies.iter().all(|(id, _)| {
                id < SLOTS
                    && b.primitives_to_nodes
                        .get(id)
                        .and_then(|&node| b.nodes.get(node as usize))
                        .is_some_and(|n| {
                            n.is_leaf()
                                && b.primitive_indices.get(n.first_index as usize)
                                    == Some(&(id as u32))
                        })
            })
            && b.nodes.len() < 2 * SLOTS
            && b.parents.len() < 2 * SLOTS
            && b.primitive_indices.len() <= SLOTS
            && b.primitives_to_nodes.len() <= SLOTS
            && b.primitive_indices_freelist.len() <= SLOTS
    })
}

pub(super) fn check_settings(settings: &ColliderTreeOptimization) {
    assert!(
        cfg!(all(
            feature = "parallel",
            not(target_arch = "wasm32"),
            not(target_os = "unknown")
        )) && settings.use_compute_task
            && !settings.optimize_in_place,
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
        self.revision = self.revision.checked_add(1).unwrap();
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
    pub delivery: Delivery,
}

pub(super) enum Delivery {
    Worker(Task<ColliderTree>),
    // Only the harness, outside all schedules, can stage a real worker
    // result for delivery on a particular step.
    Staged(Box<ColliderTree>),
}

#[derive(Resource, Default)]
pub(super) struct Jobs {
    pub slots: [[Option<Job>; 4]; 2],
    pub issued: usize,
    pub installed: usize,
    pub rejected: usize,
    pub peak: usize,
    pub peak_bytes: usize,
    // Test delivery gate. Workers remain free to finish.
    pub hold: bool,
}

impl Jobs {
    pub fn count(&self) -> usize {
        self.slots.iter().flatten().flatten().count()
    }
}

// Accessible retained buffers only. The backend's private reinsertion
// vectors and executor storage are opaque. Each job starts with fresh
// scratch, never a clone of a previously grown workspace.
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
        assert!(supported(&space.trees));
        for kind in Kind::ALL {
            let k = kind as usize;
            let tree = space.trees.tree_for_type(kind);
            let input = &mut space.inputs[k];
            for &id in tree.moved_proxies.iter() {
                input.dirty.push(id);
            }
            if jobs.slots[i][k].is_some() || tree.proxies.is_empty() {
                continue;
            }
            let ratio = input.dirty.len() as f32 / tree.proxies.len() as f32;
            let mode = settings.optimization_mode.resolve(ratio);
            if ratio == 0. && mode != TreeOptimizationMode::FullRebuild {
                continue;
            }
            let ticket = Ticket {
                site: space.id.unwrap(),
                kind,
                revision: input.revision,
                mode,
            };
            let mut snapshot = ColliderTree {
                bvh: tree.bvh.clone(),
                moved_proxies: input.dirty.clone(),
                ..default()
            };
            jobs.peak_bytes = jobs.peak_bytes.max(bytes(&snapshot));
            assert!(jobs.peak_bytes <= BUFFER_LIMIT);
            let task = AsyncComputeTaskPool::get().spawn(async move {
                optimize_tree_in_place(&mut snapshot, mode);
                assert!(bytes(&snapshot) <= BUFFER_LIMIT);
                snapshot
            });
            jobs.slots[i][k] = Some(Job {
                ticket,
                delivery: Delivery::Worker(task),
            });
            jobs.issued += 1;
            jobs.peak = jobs.peak.max(jobs.count());
        }
    }
}

fn finish(mut sites: ResMut<Sites>, mut jobs: ResMut<Jobs>) {
    if jobs.hold {
        return;
    }
    for (i, space) in sites.spaces.iter_mut().enumerate() {
        for kind in Kind::ALL {
            let k = kind as usize;
            let slot = &mut jobs.slots[i][k];
            let Some(job) = slot else { continue };
            let ticket = job.ticket;
            let output = match &mut job.delivery {
                Delivery::Worker(task) => {
                    let Some(output) = check_ready(task) else {
                        continue;
                    };
                    *slot = None;
                    output
                }
                Delivery::Staged(_) => {
                    let Delivery::Staged(output) = slot.take().unwrap().delivery else {
                        unreachable!()
                    };
                    *output
                }
            };
            jobs.peak_bytes = jobs.peak_bytes.max(bytes(&output));
            let input = &mut space.inputs[k];
            if Some(ticket.site) != space.id
                || ticket.kind != kind
                || input.revision != ticket.revision
                || *output.moved_proxies != *input.dirty
            {
                jobs.rejected += 1;
                continue;
            }
            let tree = space.trees.tree_for_type_mut(kind);
            tree.bvh = output.bvh;
            tree.workspace = output.workspace;
            input.dirty.clear();
            jobs.installed += 1;
        }
    }
}
