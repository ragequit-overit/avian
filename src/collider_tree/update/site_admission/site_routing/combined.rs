use super::*;
use maintenance::Jobs;

fn combined(routed: bool) -> (App, [Site; 2]) {
    assembled(routed, true, |_| {})
}

#[test]
#[should_panic(expected = "requires native asynchronous snapshots")]
fn site_maintenance_refuse_in_place() {
    let _ = assembled(true, true, |app| {
        app.world_mut()
            .resource_mut::<ColliderTreeOptimization>()
            .optimize_in_place = true
    });
}

#[cfg(feature = "bevy_picking")]
#[test]
#[should_panic(expected = "unqualified physics picking")]
fn site_sweep_refuse_picking() {
    let _ = assembled(true, true, |app| {
        app.add_plugins(PhysicsPickingPlugin);
    });
}

#[cfg(feature = "debug-plugin")]
#[test]
#[should_panic(expected = "unqualified debug BVH reader")]
fn site_sweep_refuse_debug() {
    let _ = assembled(true, true, |app| {
        app.add_plugins(PhysicsDebugPlugin);
    });
}

fn bullet(w: &mut World, site: Site) -> Entity {
    let e = mover(w, site, -1.);
    w.entity_mut(e).insert(LinearVelocity(Vector::X * 128.));
    assert!(w.get::<SweptCcd>(e).is_none());
    e
}

#[derive(Resource, Default)]
struct Deltas(Vec<(Entity, Vector)>);

fn record_motion(
    mut trace: ResMut<Deltas>,
    indices: Query<(Entity, &SolverBodyIndex), With<RigidBody>>,
    bodies: Res<crate::dynamics::solver::solver_body::SolverBodies>,
) {
    for (e, &index) in &indices {
        trace.0.push((e, bodies.get(index).unwrap().delta_position));
    }
}

#[derive(Debug, PartialEq)]
struct Flight {
    impact: Impact,
    delta: Vec<Vector>,
    sweep: Option<([usize; 4], Option<usize>, f32)>,
}

fn flights(routed: bool, order: &[usize], far: bool) -> [Vec<Flight>; 2] {
    let (mut app, sites) = combined(routed);
    let mut walls = [Entity::PLACEHOLDER; 2];
    let mut balls = walls;
    for &i in order {
        if i == 0 || far {
            walls[i] = wall(app.world_mut(), sites[i], i as Real * 0.5, 2.);
        }
        balls[i] = bullet(app.world_mut(), sites[i]);
        if routed {
            assert_eq!(
                key(app.world(), balls[i]),
                Key::new(ProxyId::new(0), Kind::Dynamic)
            );
        }
    }
    record_flights(app, order, walls, balls)
}

fn record_flights(
    mut app: App,
    order: &[usize],
    walls: [Entity; 2],
    balls: [Entity; 2],
) -> [Vec<Flight>; 2] {
    observe_momentum(&mut app, balls);
    app.init_resource::<Deltas>().add_systems(
        PhysicsSchedule,
        (
            record_motion
                .after(SolverSystems::Restitution)
                .before(SolverSystems::ContinuousCollision),
            record_motion
                .after(SolverSystems::ContinuousCollision)
                .before(SolverSystems::Finalize),
        ),
    );
    let mut frames = [vec![], vec![]];
    for _ in 0..2 {
        let w = app.world_mut();
        let before = balls.map(|e| w.get::<LinearVelocity>(e).map(|v| v.x));
        w.resource_mut::<Deltas>().0.clear();
        w.resource_mut::<routing::Sweeps>().0.clear();
        w.resource_mut::<Velocities>()
            .samples
            .iter_mut()
            .for_each(Vec::clear);
        app.update();
        let w = app.world();
        for &i in order {
            let e = balls[i];
            let state = sample(w, e, &walls);
            let applied = momentum(w, i, before[i].unwrap(), state.vel.x);
            let delta = w
                .resource::<Deltas>()
                .0
                .iter()
                .filter_map(|&(b, d)| (b == e).then_some(d))
                .collect();
            let sweep = w
                .resource::<routing::Sweeps>()
                .0
                .iter()
                .find(|s| s.0 == e)
                .map(|&(_, entries, hit, t)| {
                    let target = hit.map(|(c, o)| {
                        assert_eq!(c, e);
                        walls.iter().position(|&wall| wall == o).unwrap()
                    });
                    (entries, target, t)
                });
            frames[i].push(Flight {
                impact: Impact { state, applied },
                delta,
                sweep,
            });
        }
    }
    frames
}

#[test]
fn site_sweep_automatic() {
    for far in [true, false] {
        let [a, _] = flights(false, &[0], far);
        let [_, b] = flights(false, &[1], far);
        let [_, wrong] = flights(false, &[0, 1], far);
        assert_eq!(wrong, a);
        assert_ne!(wrong, b);
        let controls = [a, b];
        for (i, trace) in controls.iter().enumerate() {
            let first = &trace[0];
            let next = &trace[1].impact;
            eprintln!(
                "role {i}, far {far}, {:?} {:?}, next {:?}, net {}",
                first.sweep, first.delta, next.state, next.applied.net
            );
            let (entries, target, t) = first.sweep.unwrap();
            assert_eq!(entries, [0, 1, 1, 0]);
            assert_eq!(target, (i == 0 || far).then_some(i));
            assert!((first.delta[0].x - 2.).abs() < 0.000001);
            assert_eq!(first.delta[1], first.delta[0] * t);
            assert!((first.impact.state.pos.x + 1. - Real::from(2. * t)).abs() < 0.000001);
            assert!(first.impact.state.edges.is_empty());
            assert_eq!(first.impact.applied.magnitude, 0.);
            assert_eq!(first.impact.state.absolute_total, 0.);
            if target.is_some() {
                assert!(t < 1.);
                assert_eq!(next.state.edges, [(i, true)]);
                assert_eq!(next.applied.net, -128.);
                assert!(next.state.contact_total.x < -128.);
            } else {
                assert_eq!(t, 1.);
                assert_eq!(next.applied.magnitude, 0.);
                assert!(next.state.edges.is_empty());
            }
        }
        for order in [[0, 1], [1, 0]] {
            assert_eq!(flights(true, &order, far), controls);
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Case {
    Moving,
    Child,
    Dynamic,
    Standalone,
    None,
    Exclusions,
    Separated,
    Empty,
}

fn selected(routed: bool, case: Case) -> (RVector, Vector, f32, Option<f32>) {
    let (mut app, [a, b]) = combined(routed);
    let w = app.world_mut();
    let (body, shape) = if matches!(case, Case::Child) {
        let e = spawn(
            w,
            (
                a,
                RigidBody::Dynamic,
                Position(xy(-1., 0.75)),
                LinearVelocity(Vector::X * 128.),
                SleepingDisabled,
            ),
        );
        let child = spawn(
            w,
            (
                ChildOf(e),
                OwnedBy(e),
                ball(),
                CollisionLayers::from_bits(1, 2),
            ),
        );
        (e, child)
    } else {
        let e = mover(
            w,
            a,
            if matches!(case, Case::Separated) {
                0.335
            } else {
                -1.
            },
        );
        w.entity_mut(e).insert(LinearVelocity(Vector::X * 128.));
        (e, e)
    };
    let target = |w: &mut World, site, x| {
        if matches!(case, Case::Standalone) {
            return spawn(
                w,
                (
                    site,
                    Position(xy(x + 0.0625, 0.)),
                    slab(2.),
                    CollisionLayers::from_bits(2, 1),
                ),
            );
        }
        let e = wall(w, site, x, 2.);
        match case {
            Case::Moving => {
                w.entity_mut(e)
                    .insert((RigidBody::Kinematic, LinearVelocity(Vector::NEG_X * 16.)));
            }
            Case::Dynamic | Case::Empty => {
                w.entity_mut(e).insert(RigidBody::Dynamic);
            }
            _ => (),
        }
        w.flush();
        e
    };
    let local = (!matches!(case, Case::Empty)).then(|| target(w, a, 0.5));
    if routed {
        target(w, b, 0.);
    }
    if matches!(case, Case::Exclusions) {
        let sensor = wall(w, a, 0., 2.);
        w.entity_mut(sensor).insert(Sensor);
        let layers = wall(w, a, 0.25, 2.);
        w.entity_mut(layers).insert(CollisionLayers::NONE);
    }
    let filter = match case {
        Case::Dynamic | Case::Empty => Some(CcdFilter::DYNAMIC),
        Case::Standalone => Some(CcdFilter::STANDALONE),
        Case::None => Some(CcdFilter::NONE),
        _ => None,
    };
    if let Some(f) = filter {
        w.entity_mut(body)
            .insert(SweptCcd::new().with_filter(f).with_mode(SweepMode::Linear));
    }
    if matches!(case, Case::Separated) {
        app.add_systems(
            PhysicsSchedule,
            (move |graph: Res<ContactGraph>| {
                let (_, pair) = graph.get(shape, local.unwrap()).unwrap();
                assert!(!pair.is_touching());
                assert_eq!(pair.speculative_distance, 0.);
            })
            .after(SolverSystems::Restitution)
            .before(SolverSystems::ContinuousCollision),
        );
    }
    app.update();
    let w = app.world();
    let traces = &w.resource::<routing::Sweeps>().0;
    let pos = w.get::<Position>(body).unwrap().0;
    eprintln!("{case:?} {routed} {pos:?} {traces:?}");
    let t = if matches!(case, Case::None) {
        assert!(traces.is_empty());
        assert!((pos.x - 1.).abs() < 0.000001);
        1.
    } else {
        let &[(owner, entries, hit, t)] = traces.as_slice() else {
            panic!()
        };
        assert_eq!(owner, body);
        assert_eq!(
            entries,
            match case {
                Case::Dynamic | Case::Empty => [1, 0, 0, 0],
                Case::Standalone => [0, 0, 0, 1],
                _ => [0, 1, 1, 0],
            }
        );
        assert_eq!(hit, local.map(|e| (shape, e)));
        assert_eq!(t < 1., local.is_some());
        if matches!(case, Case::Moving) {
            assert!(pos.x < 0.3);
        }
        t
    };
    let graph = w.resource::<ContactGraph>();
    let distance = local.and_then(|e| graph.get(shape, e)).map(|(_, p)| {
        assert!(!p.is_touching());
        p.speculative_distance
    });
    if matches!(case, Case::Separated) {
        assert!(distance.unwrap() >= 2.);
    }
    assert_eq!(graph.active_pairs().len(), usize::from(distance.is_some()));
    (pos, w.get::<LinearVelocity>(body).unwrap().0, t, distance)
}

#[test]
fn site_sweep_selection() {
    use Case::*;
    for case in [
        Moving, Child, Dynamic, Standalone, None, Exclusions, Separated, Empty,
    ] {
        assert_eq!(selected(false, case), selected(true, case));
    }
}

#[test]
fn site_sweep_refusal() {
    for mover_invalid in [true, false] {
        for unpublished in [true, false] {
            let (mut app, [a, b]) = combined(true);
            let w = app.world_mut();
            let invalid = Site { generation: 0, ..a };
            let site = |bad| if bad && unpublished { invalid } else { a };
            let body = bullet(w, site(mover_invalid));
            let target = wall(w, site(!mover_invalid), 0.5, 2.);
            let bad = if mover_invalid { body } else { target };
            if unpublished {
                assert_eq!(key(w, bad), Key::PLACEHOLDER);
            } else {
                w.entity_mut(bad).insert(b);
                assert_ne!(key(w, bad), Key::PLACEHOLDER);
            }
            let eye = caster(w, a);
            let elapsed = w.resource::<Time<Physics>>().elapsed();
            app.update();
            assert_eq!(app.world().resource::<Time<Physics>>().elapsed(), elapsed);
            let w = app.world_mut();
            assert_eq!(w.get::<Position>(body).unwrap().0.x, -1.);
            assert!(w.resource::<routing::Sweeps>().0.is_empty());
            assert_eq!(w.resource::<Jobs>().issued, 0);
            check_caster(w, eye, None);
            w.entity_mut(bad).insert(a);
            if unpublished {
                w.entity_mut(bad).insert(ColliderDisabled);
                w.flush();
                w.entity_mut(bad).remove::<ColliderDisabled>();
                w.flush();
            }
            assert!(!available(w, a));
            app.update();
            let w = app.world_mut();
            assert!(available(w, a));
            assert_eq!(w.resource::<routing::Sweeps>().0[0].2, Some((body, target)));
            bounds(w, 0, target);
        }
    }
}

#[test]
fn site_sweep_queries_and_slide() {
    for local in [true, false] {
        let control = queries(combined(false), false, 0, local);
        for index in [0, 1] {
            let (mut app, sites) = combined(true);
            app.world_mut().resource_mut::<Jobs>().hold = true;
            assert_eq!(queries((app, sites), true, index, local), control);
        }
    }
}

#[test]
fn site_sweep_schedule() {
    use bevy::ecs::system::{IntoSystem, System, SystemAccess};
    for routed in [false, true] {
        let (mut app, _) = combined(routed);
        app.update();
        let w = app.world();
        let schedule = app.get_schedule(PhysicsSchedule).unwrap();
        let systems = schedule.systems_with_access().unwrap().collect::<Vec<_>>();
        let one = |set| {
            let members = schedule.graph().systems_in_set(set).unwrap();
            assert_eq!(members.len(), 1);
            systems
                .iter()
                .position(|(id, _)| members.contains(id))
                .unwrap()
        };
        let index = |ty| {
            systems
                .iter()
                .position(|(_, s)| s.system_type() == ty)
                .unwrap()
        };
        let pre = index(if routed {
            IntoSystem::into_system(update_site_aabbs::<Collider>).system_type()
        } else {
            IntoSystem::into_system(update_moved_collider_aabbs::<Collider>).system_type()
        });
        let collect = one(BroadPhaseSystems::CollectCollisions.intern());
        let begin = one(ColliderTreeSystems::BeginOptimize.intern());
        let narrow = one(NarrowPhaseSystems::Update.intern());
        let bounce = one(SolverSystems::Restitution.intern());
        let ccd = one(SolverSystems::ContinuousCollision.intern());
        let end = one(ColliderTreeSystems::EndOptimize.intern());
        let clear = index(if routed {
            IntoSystem::into_system(clear_site_moves).system_type()
        } else {
            IntoSystem::into_system(clear_moved_proxies).system_type()
        });
        let post = index(if routed {
            IntoSystem::into_system(update_site_solver_aabbs::<Collider>).system_type()
        } else {
            IntoSystem::into_system(update_solver_body_aabbs::<Collider>).system_type()
        });
        let order = [pre, collect, begin, narrow, bounce, ccd, end, clear, post];
        eprintln!("routed {routed} order {order:?}");
        assert!(order.windows(2).all(|p| p[0] < p[1]));
        let finalize = schedule
            .graph()
            .systems_in_set(SolverSystems::Finalize.intern())
            .unwrap();
        for (i, (id, _)) in systems.iter().enumerate() {
            if finalize.contains(id) {
                assert!(ccd < i && i < clear);
            }
        }
        if !routed {
            assert!(!w.contains_resource::<Sites>() && !w.contains_resource::<Jobs>());
            let site_id = w.component_id::<Sites>().unwrap();
            let global = w.component_id::<ColliderTrees>().unwrap();
            for i in [pre, clear, post] {
                let SystemAccess::Shared(access) = systems[i].1.access() else {
                    panic!()
                };
                assert!(access.combined_access().has_write(global));
                assert!(!access.combined_access().has_read(site_id));
            }
            continue;
        }
        let sites = w.component_id::<Sites>().unwrap();
        let jobs = w.component_id::<Jobs>().unwrap();
        let global = w.component_id::<ColliderTrees>().unwrap();
        let mut readers = vec![];
        for (i, (_, s)) in systems.iter().enumerate() {
            let SystemAccess::Shared(set) = s.access() else {
                continue;
            };
            let a = set.combined_access();
            if a.has_read(global) || a.has_read(sites) {
                readers.push(i);
                assert!(a.has_read(sites));
                assert_eq!(
                    a.has_write(sites),
                    [pre, begin, end, clear, post].contains(&i)
                );
                assert_eq!(a.has_write(jobs), i == begin || i == end);
            }
        }
        assert_eq!(readers, [pre, collect, begin, ccd, end, clear, post]);
        let fixed = app.get_schedule(FixedPostUpdate).unwrap();
        let close = IntoSystem::into_system(routing::close_spatial_reads).system_type();
        let mut casters = 0;
        let mut closed = false;
        for (_, s) in fixed.systems_with_access().unwrap() {
            let SystemAccess::Shared(set) = s.access() else {
                continue;
            };
            let a = set.combined_access();
            if s.system_type() == close {
                assert!(a.has_write(sites));
                closed = true;
            }
            if a.has_read(global) {
                assert!(closed && a.has_read(sites) && !a.has_write(sites));
                casters += 1;
            }
        }
        assert_eq!(casters, 2);
    }
}

fn held() -> (App, [Site; 2]) {
    let (mut app, sites) = combined(true);
    app.world_mut().resource_mut::<Sites>().limit = Some(maintenance::SLOTS);
    app.world_mut().resource_mut::<Jobs>().hold = true;
    (app, sites)
}

// Synchronize only the test driver between updates. Leave the original
// handles and outputs untouched for the scheduled nonblocking poll.
fn wait_ready(w: &World) {
    let jobs = w.resource::<Jobs>();
    assert!(jobs.hold && jobs.count() > 0);
    for job in jobs.slots.iter().flatten().flatten() {
        while !job.task.is_finished() {
            std::thread::yield_now();
        }
    }
}

fn release(app: &mut App) {
    app.world_mut().resource_mut::<Jobs>().hold = false;
    app.update();
    app.world_mut().resource_mut::<Jobs>().hold = true;
}

fn totals(w: &World) -> (usize, usize, usize, usize) {
    let jobs = w.resource::<Jobs>();
    assert_eq!(jobs.issued, jobs.installed + jobs.rejected + jobs.count());
    (jobs.issued, jobs.installed, jobs.rejected, jobs.count())
}

#[test]
fn site_maintenance_adaptive() {
    use TreeOptimizationMode::*;
    let (mut app, sites) = held();
    let walls = sites.map(|site| {
        (0..maintenance::SLOTS)
            .map(|i| wall(app.world_mut(), site, i as Real, 1.))
            .collect::<Vec<_>>()
    });
    let k = Kind::Static as usize;
    for (round, counts, modes) in [
        (0, [16, 16], [FullRebuild; 2]),
        (1, [1, 5], [Reinsert, PartialRebuild]),
        (2, [9, 1], [FullRebuild, Reinsert]),
    ] {
        let w = app.world_mut();
        if round != 0 {
            for (row, count) in walls.iter().zip(counts) {
                for &e in &row[..count] {
                    w.get_mut::<Position>(e).unwrap().0.x += 20.;
                }
            }
        }
        app.update();
        let w = app.world_mut();
        for i in 0..2 {
            let space = &w.resource::<Sites>().spaces[i];
            assert_eq!(space.inputs[k].dirty.len(), counts[i]);
            assert!(pending(space).is_empty());
            let ticket = w.resource::<Jobs>().slots[i][k].as_ref().unwrap().ticket;
            assert_eq!(
                (ticket.site, ticket.kind, ticket.mode),
                (sites[i], Kind::Static, modes[i])
            );
        }
        wait_ready(w);
        let before = w
            .resource::<Sites>()
            .spaces
            .each_ref()
            .map(|s| s.trees.static_tree.bvh.nodes.as_ptr());
        release(&mut app);
        let w = app.world();
        let retained = w.resource::<Jobs>().delivered_bytes;
        let n = (round + 1) * 2;
        assert_eq!(totals(w), (n, n, 0, 0));
        eprintln!(
            "adaptive {counts:?} {modes:?}, ready bytes {retained}, largest input/output {}",
            w.resource::<Jobs>().peak_bytes
        );
        for (i, row) in walls.iter().enumerate() {
            let space = &w.resource::<Sites>().spaces[i];
            assert_ne!(space.trees.static_tree.bvh.nodes.as_ptr(), before[i]);
            assert!(space.inputs[k].dirty.is_empty());
            for &e in row {
                bounds(w, i, e);
            }
        }
    }
}

fn fill(w: &mut World, site: Site, offset: Real) -> Vec<Entity> {
    let mut entities = vec![];
    for i in 0..maintenance::SLOTS as u32 {
        for kind in Kind::ALL {
            let bundle = (
                site,
                Position(xy(offset + i as Real, kind as u8 as Real)),
                ball(),
            );
            let e = match kind {
                Kind::Static => spawn(w, (bundle, RigidBody::Static)),
                Kind::Dynamic => spawn(w, (bundle, RigidBody::Dynamic, SleepingDisabled)),
                Kind::Kinematic => spawn(w, (bundle, RigidBody::Kinematic)),
                Kind::Standalone => spawn(w, bundle),
            };
            assert_eq!(key(w, e), Key::new(ProxyId::new(i), kind));
            entities.push(e);
        }
    }
    entities
}

#[test]
fn site_maintenance_retire_saturated() {
    let (mut app, mut sites) = held();
    let mut residents = sites.map(|s| fill(app.world_mut(), s, 0.));
    let mut previous = None;
    for cycle in 0..4 {
        let w = app.world_mut();
        if cycle != 0 {
            for row in &residents {
                for &e in row {
                    w.get_mut::<Position>(e).unwrap().0.x += 32.;
                }
            }
        }
        app.update();
        let w = app.world_mut();
        let base = cycle * 12;
        assert_eq!(totals(w), (base + 8, cycle * 8, cycle * 4, 8));
        wait_ready(w);
        let old = sites[0];
        assert!(w.resource::<ContactGraph>().active_pairs().is_empty());
        for e in residents[0].drain(..) {
            w.despawn(e);
        }
        w.flush();
        old.close(w).unwrap();
        sites[0] = Site::open(w, old.root).unwrap();
        assert_ne!(old, sites[0]);
        residents[0] = fill(w, sites[0], 100. * (cycle + 1) as Real);
        app.update();
        let w = app.world();
        assert_eq!(totals(w), (base + 8, cycle * 8, cycle * 4, 8));
        let space = &w.resource::<Sites>().spaces[0];
        for (k, input) in space.inputs.iter().enumerate() {
            assert_eq!(input.dirty.len(), maintenance::SLOTS);
            let ticket = w.resource::<Jobs>().slots[0][k].as_ref().unwrap().ticket;
            assert_eq!(ticket.site, old);
            if cycle == 0 {
                assert_eq!(ticket.revision, input.revision);
            }
        }
        release(&mut app);
        let w = app.world();
        let retained = w.resource::<Jobs>().delivered_bytes;
        assert_eq!(totals(w), (base + 8, cycle * 8 + 4, cycle * 4 + 4, 0));
        for (i, row) in residents.iter().enumerate() {
            for &e in row {
                bounds(w, i, e);
            }
        }
        app.update();
        assert_eq!(
            totals(app.world()),
            (base + 12, cycle * 8 + 4, cycle * 4 + 4, 4)
        );
        wait_ready(app.world());
        release(&mut app);
        let w = app.world();
        assert_eq!(totals(w), (base + 12, cycle * 8 + 8, cycle * 4 + 4, 0));
        let jobs = w.resource::<Jobs>();
        assert_eq!(jobs.peak, 8);
        let mut live = 0;
        for s in &w.resource::<Sites>().spaces {
            assert!(pending(s).is_empty());
            for (t, input) in s.trees.iter_trees().zip(&s.inputs) {
                assert!(input.dirty.is_empty());
                live += maintenance::bytes(t) + input.dirty.retained_bytes();
            }
        }
        assert!(retained <= jobs.peak * maintenance::BUFFER_LIMIT);
        assert!(live <= jobs.peak * (maintenance::BUFFER_LIMIT + maintenance::SLOTS * 8));
        let sizes = (retained, live, jobs.peak_bytes);
        eprintln!(
            "cycle {cycle}, jobs {:?}, ready/live/largest {sizes:?}, fixed {} bytes",
            totals(w),
            size_of::<Jobs>()
        );
        if let Some(previous) = previous {
            assert_eq!(sizes, previous);
        }
        previous = Some(sizes);
    }
}

#[derive(Resource, Default)]
struct AfterFinish([Vec<Key>; 2]);

fn watch_moves(app: &mut App) {
    observe(app);
    app.init_resource::<AfterFinish>().add_systems(
        PhysicsSchedule,
        (|sites: Res<Sites>, mut trace: ResMut<AfterFinish>| {
            trace.0 = sites.spaces.each_ref().map(pending);
        })
        .after(ColliderTreeSystems::EndOptimize)
        .after(PhysicsStepSystems::Finalize)
        .before(clear_site_moves),
    );
}

#[test]
fn site_maintenance_replacement_and_refit() {
    for edit in 0..3 {
        let (mut app, [a, b]) = held();
        watch_moves(&mut app);
        let w = app.world_mut();
        let peer = wall(w, a, 2., 1.);
        let mut target = wall(w, b, 2., 1.);
        let eye = caster(w, b);
        let original = key(w, target);
        assert_eq!(original, key(w, peer));
        app.update();
        let w = app.world_mut();
        check_peer(w, b, target, eye, Some(0));
        wait_ready(w);
        let k = Kind::Static as usize;
        let ticket = w.resource::<Jobs>().slots[1][k].as_ref().unwrap().ticket;
        match edit {
            0 => {
                w.entity_mut(target).insert(slab(1.));
            }
            1 => {
                w.get_mut::<Position>(target).unwrap().0.x += 4.;
            }
            _ => {
                w.despawn(target);
                w.flush();
                target = wall(w, b, 6., 1.);
            }
        }
        w.flush();
        let space = &w.resource::<Sites>().spaces[1];
        if edit != 1 {
            assert!(space.inputs[k].revision > ticket.revision);
        }
        assert_eq!(key(w, target), original);
        let ptr = space.trees.static_tree.bvh.nodes.as_ptr();
        release(&mut app);
        let w = app.world_mut();
        assert_eq!(totals(w), (2, 1, 1, 0));
        let space = &w.resource::<Sites>().spaces[1];
        assert_eq!(space.id, Some(ticket.site));
        assert_eq!(space.trees.static_tree.bvh.nodes.as_ptr(), ptr);
        assert_eq!(&*space.inputs[k].dirty, &[original.id()]);
        assert_eq!(w.resource::<Before>().keys[1], [original]);
        assert_eq!(w.resource::<AfterFinish>().0[1], [original]);
        assert!(pending(space).is_empty());
        check_peer(w, b, target, eye, Some(usize::from(edit != 0)));
        app.update();
        assert!(app.world().resource::<Before>().keys[1].is_empty());
        wait_ready(app.world());
        release(&mut app);
        assert_eq!(totals(app.world()), (3, 2, 1, 0));
        bounds(app.world(), 1, target);
    }
}

#[test]
fn site_maintenance_outstanding_service() {
    let (mut app, [a, b]) = held();
    watch_moves(&mut app);
    let w = app.world_mut();
    let walls = [wall(w, a, 0.5, 2.), wall(w, b, 0., 2.)];
    w.entity_mut(walls[1])
        .insert((Reject, ActiveCollisionHooks::FILTER_PAIRS, slab(2.)));
    let balls = [a, b].map(|site| {
        let e = mover(w, site, -1.);
        w.entity_mut(e).insert(LinearVelocity::ZERO);
        e
    });
    let eye = caster(w, a);
    app.update();
    let w = app.world_mut();
    assert_eq!(totals(w), (4, 0, 0, 4));
    wait_ready(w);
    let id = key(w, balls[0]);
    assert_eq!(id, key(w, balls[1]));
    for e in balls {
        w.entity_mut(e).insert(LinearVelocity(Vector::X * 128.));
    }
    app.update();
    let w = app.world();
    check_caster(w, eye, Some(walls[0]));
    assert_eq!(totals(w), (4, 0, 0, 4));
    for i in 0..2 {
        assert!(
            w.resource::<routing::Sweeps>()
                .0
                .iter()
                .any(|s| s.2 == Some((balls[i], walls[i])))
        );
        let space = &w.resource::<Sites>().spaces[i];
        assert_eq!(pending(space), [id]);
        let old = w.resource::<Jobs>().slots[i][0].as_ref().unwrap().ticket;
        assert!(space.inputs[0].revision > old.revision);
        bounds(w, i, balls[i]);
    }
    release(&mut app);
    let w = app.world();
    assert_eq!(totals(w), (4, 2, 2, 0));
    for i in 0..2 {
        assert_eq!(w.resource::<Before>().keys[i], [id]);
        assert_eq!(w.resource::<AfterFinish>().0[i], [id]);
        let s = &w.resource::<Sites>().spaces[i];
        assert_eq!(&*s.inputs[0].dirty, &[id.id()]);
        bounds(w, i, balls[i]);
    }
    assert_eq!(w.resource::<Refused>().0, [(balls[1], walls[1])]);
    assert_eq!(sample(w, balls[0], &walls).edges, [(0, true)]);
    assert_eq!(sample(w, balls[0], &walls).vel, Vector::ZERO);
    let ghost = sample(w, balls[1], &walls);
    assert!(ghost.edges.is_empty());
    assert_eq!(ghost.vel.x, 128.);
    assert_eq!(ghost.absolute_total, 0.);
    let next = w.resource::<Sites>().spaces.each_ref().map(pending);
    assert!(!next[1].is_empty());
    app.update();
    assert_eq!(app.world().resource::<Before>().keys, next);
}

#[test]
fn site_sweep_retag_and_repair() {
    let (mut app, [a, b]) = combined(true);
    let w = app.world_mut();
    let wall = wall(w, a, 2., 2.);
    let eye = caster(w, a);
    app.update();
    check_caster(app.world(), eye, Some(wall));
    let w = app.world_mut();
    let body = bullet(w, a);
    let old = key(w, wall);
    w.entity_mut(wall).insert((b, slab(2.)));
    w.flush();
    assert_eq!(key(w, wall), old);
    assert!(w.resource::<Sites>().refusals.contains(&wall));
    w.get_mut::<Position>(wall).unwrap().0.x -= 1.5;
    app.update();
    let w = app.world_mut();
    assert_eq!(w.get::<Position>(body).unwrap().0.x, -1.);
    check_caster(w, eye, None);
    w.entity_mut(wall).insert(a);
    assert!(!available(w, a));
    app.update();
    let w = app.world();
    assert_eq!(w.resource::<routing::Sweeps>().0[0].2, Some((body, wall)));
    assert_eq!(w.get::<RayHits>(eye).unwrap()[0].distance, 0.5);
    bounds(w, 0, wall);
}

#[test]
fn site_maintenance_population_limit() {
    let (mut app, [a, _]) = combined(true);
    let w = app.world_mut();
    let e = bullet(w, a);
    for i in 0..maintenance::SLOTS {
        wall(w, a, 10. + i as Real, 1.);
    }
    let extra = wall(w, a, 0., 1.);
    // Lower the private test bound over an already allocated table.
    w.resource_mut::<Sites>().limit = Some(maintenance::SLOTS);
    app.update();
    let w = app.world_mut();
    assert_eq!(totals(w), (0, 0, 0, 0));
    assert_eq!(w.get::<Position>(e).unwrap().0.x, -1.);
    assert!(!available(w, a));
    w.despawn(extra);
    w.flush();
    // Retained holes still count against the fixture limit. Retire this
    // occupancy instead of claiming that a smaller count frees capacity.
    assert!(!maintenance::supported(
        &w.resource::<Sites>().spaces[0].trees,
        maintenance::SLOTS,
        None
    ));
}

#[test]
fn site_sweep_child_binding() {
    let (mut app, [a, b]) = combined(true);
    let w = app.world_mut();
    let owner = spawn(
        w,
        (
            a,
            RigidBody::Dynamic,
            Position(xy(-1., 0.75)),
            LinearVelocity(Vector::X * 128.),
        ),
    );
    let child = spawn(w, (OwnedBy(owner), ChildOf(owner), ball()));
    let sibling = spawn(
        w,
        (
            OwnedBy(owner),
            ChildOf(owner),
            ball(),
            CollisionLayers::NONE,
        ),
    );
    let target = wall(w, a, 0.5, 2.);
    let foreign = spawn(w, (b, RigidBody::Dynamic));
    w.entity_mut(sibling).insert(OwnedBy(foreign));
    app.update();
    let w = app.world_mut();
    assert!(w.resource::<routing::Sweeps>().0.is_empty());
    assert_eq!(w.get::<Position>(owner).unwrap().0.x, -1.);
    w.entity_mut(sibling).insert(OwnedBy(owner));
    app.update();
    let trace = &app.world().resource::<routing::Sweeps>().0;
    assert_eq!(trace[0].1, [0, 2, 2, 0]);
    assert_eq!(trace[0].2, Some((child, target)));
}

fn self_link(moving: bool) {
    let (mut app, [a, b]) = combined(true);
    let w = app.world_mut();
    let target = wall(w, a, 0.5, 2.);
    wall(w, b, 0., 2.);
    let body = bullet(w, a);
    let eye = caster(w, a);
    w.flush();
    let e = if moving { body } else { target };
    let kind = if moving { Kind::Dynamic } else { Kind::Static };
    let attached = |w: &World| {
        assert_eq!(w.get::<ColliderOf>(e).unwrap().body, e);
        assert_eq!(&**w.get::<RigidBodyColliders>(e).unwrap(), &[e]);
        check(w, a, e, kind, Some(e));
    };
    attached(w);
    let original = w.resource::<Sites>().live[&e];
    w.entity_mut(e).remove::<ColliderOf>();
    w.flush();
    assert!(w.get::<ColliderOf>(e).is_none());
    assert!(w.get::<RigidBodyColliders>(e).is_none());
    assert!(w.get::<Collider>(e).is_some() && w.get::<ColliderDisabled>(e).is_none());
    assert_eq!(Kind::from_body(w.get::<RigidBody>(e).copied()), kind);
    assert_eq!(w.get::<Site>(e), Some(&a));
    assert_eq!(w.get::<Mass>(body).unwrap().0, 1.);
    assert_eq!(w.get::<LinearVelocity>(body).unwrap().0, Vector::X * 128.);
    check(w, a, e, Kind::Standalone, None);
    let standalone = Key::new(ProxyId::new(0), Kind::Standalone);
    assert_eq!(key(w, e), standalone);
    assert_eq!(
        w.resource::<Sites>().live[&e],
        Admission {
            key: standalone,
            ..original
        }
    );
    assert!(!available(w, a));
    let start = w.resource::<Time<Physics>>().elapsed();
    app.update();
    let w = app.world_mut();
    let elapsed = w.resource::<Time<Physics>>().elapsed();
    let x = w.get::<Position>(body).unwrap().0.x;
    let direct = available(w, a);
    eprintln!(
        "{kind:?} {:?} -> {standalone:?}, time {start:?} -> {elapsed:?}, x {x}, sweeps {:?}, jobs {:?}, rays {}, direct {direct}",
        original.key,
        w.resource::<routing::Sweeps>().0,
        totals(w),
        w.get::<RayHits>(eye).unwrap().len()
    );
    assert_eq!((elapsed, x), (start, -1.));
    assert_eq!(w.get::<LinearVelocity>(body).unwrap().0, Vector::X * 128.);
    assert!(w.resource::<ContactGraph>().active_pairs().is_empty());
    assert!(w.resource::<routing::Sweeps>().0.is_empty());
    assert_eq!(totals(w), (0, 0, 0, 0));
    check_caster(w, eye, None);
    assert!(!direct);
    w.entity_mut(e).insert(ColliderOf { body: e });
    w.flush();
    attached(w);
    assert_eq!(w.resource::<Sites>().live[&e], original);
    assert!(!available(w, a));
    let empty = Entity::PLACEHOLDER;
    let repaired = record_flights(app, &[1], [empty, target], [empty, body]);
    assert_eq!(repaired, flights(false, &[1], true));
}

#[test]
fn site_sweep_missing_mover_link() {
    self_link(true);
}

#[test]
fn site_sweep_missing_wall_link() {
    self_link(false);
}

#[derive(Resource, Default, Debug, PartialEq)]
struct CheckCounts {
    selections: usize,
    casters: usize,
    complete: usize,
    participants: usize,
    // Admission binding checks, native proxy slots and native leaves.
    local: [[usize; 3]; 2],
}

fn sample_checks(
    c: &routing::Checks,
    read: impl Fn(&core::sync::atomic::AtomicUsize) -> usize,
) -> CheckCounts {
    CheckCounts {
        selections: read(&c.selections),
        casters: read(&c.casters),
        complete: read(&c.complete),
        participants: read(&c.participants),
        local: c
            .spaces
            .each_ref()
            .map(|s| [&s.bindings, &s.slots, &s.leaves].map(&read)),
    }
}

fn take_checks(c: &routing::Checks) -> CheckCounts {
    sample_checks(c, |n| n.swap(0, Ordering::Relaxed))
}

#[test]
fn site_sweep_read_only_condition() {
    let (mut app, [a, b]) = combined(true);
    app.init_resource::<routing::Checks>();
    let target = wall(app.world_mut(), a, 0., 1.);
    let body = mover(app.world_mut(), a, -0.125);
    let peer = wall(app.world_mut(), b, 2., 1.);
    app.update();
    let w = app.world_mut();
    // Exercise the retained-pair check as well as the automatic sweep preflight.
    assert!(w.resource::<ContactGraph>().contains(body, target));
    let snapshot = |w: &World| sample_checks(w.resource(), |n| n.load(Ordering::Relaxed));
    let before = snapshot(w);
    assert_ne!(before, CheckCounts::default());
    assert!(w.run_system_once(routing::may_advance).unwrap());
    let accepted = snapshot(w);
    w.entity_mut(peer).insert(a);
    let retagged = snapshot(w);
    assert!(!w.run_system_once(routing::may_advance).unwrap());
    let refused = snapshot(w);
    eprintln!(
        "condition before {before:?}, accepted {accepted:?}, retagged {retagged:?}, refused {refused:?}"
    );
    assert_eq!(accepted, before);
    assert_eq!(refused, retagged);
}

fn sample_step(checks: Res<routing::Checks>, mut step: ResMut<CheckCounts>) {
    *step = take_checks(&checks);
}

#[test]
fn site_sweep_request_access() {
    let (mut app, [a, b]) = combined(true);
    app.init_resource::<routing::Checks>()
        .init_resource::<CheckCounts>()
        .add_systems(
            PhysicsSchedule,
            sample_step.in_set(PhysicsStepSystems::Last),
        );
    let target = wall(app.world_mut(), a, 2., 2.);
    let eye = caster(app.world_mut(), a);
    let mut distances = None;
    for peer in [0, 1, 4097] {
        if peer == 1 {
            let other = wall(app.world_mut(), b, 1., 2.);
            assert_eq!(key(app.world(), target), key(app.world(), other));
        }
        if peer == 4097 {
            for i in 0..4096 {
                wall(app.world_mut(), b, 10. + ((i * 1543) % 4096) as Real, 1.);
            }
        }
        app.update();
        let w = app.world_mut();
        check_caster(w, eye, Some(target));
        let hits = (
            w.get::<RayHits>(eye).unwrap()[0].distance,
            w.get::<ShapeHits>(eye).unwrap()[0].distance,
        );
        if let Some(previous) = distances.replace(hits) {
            assert_eq!(hits, previous);
        }
        let scheduled = take_checks(w.resource());
        let scheduled_visits = visits(w);
        let direct = w
            .run_system_once(move |mut m: MoveAndSlide| {
                m.at_site(a, |m| {
                    m.spatial_query
                        .cast_ray(RVector::ZERO, Dir::X, 4., true, &default())
                        .unwrap()
                })
            })
            .unwrap()
            .unwrap();
        assert_eq!((direct.entity, direct.distance), (target, 2.));
        let scoped = take_checks(w.resource());
        let scoped_visits = visits(w);
        let stale = Site { generation: 0, ..a };
        let result = w
            .run_system_once(move |mut m: MoveAndSlide| m.at_site(stale, |_| panic!("stale grant")))
            .unwrap();
        assert!(result.is_err());
        let denied = take_checks(w.resource());
        let step = w.resource::<CheckCounts>();
        eprintln!(
            "peer {peer}, step {step:?}, scheduled {scheduled:?} {scheduled_visits:?}, direct {scoped:?} {scoped_visits:?}, stale {denied:?}"
        );
        // Preflight pays the step-wide validation. Selection does none.
        assert_eq!(step.complete, 1);
        assert_eq!(step.participants, 1 + peer);
        assert_eq!(step.local[0][2], 1);
        assert_eq!(step.local[1][2], peer);
        assert_eq!(scheduled_visits, [8, 0]);
        assert_eq!(scoped_visits, [4, 0]);
        assert_eq!(visits(w), [0, 0]);
        assert_eq!(
            scheduled,
            CheckCounts {
                selections: 2,
                casters: 1,
                ..default()
            }
        );
        for check in [scoped, denied] {
            assert_eq!(
                check,
                CheckCounts {
                    selections: 1,
                    ..default()
                }
            );
        }
        w.run_system_once(move |mut q: SpatialQuery| {
            for _ in 0..16 {
                q.at_site(a, |q| {
                    let mut callbacks = 0;
                    q.aabb_intersections_with_aabb_callback(
                        ColliderAabb::new(RVector::ZERO, Vector::splat(4.)),
                        |e| {
                            assert_eq!(e, target);
                            callbacks += 1;
                            true
                        },
                    );
                    assert_eq!(callbacks, 1);
                    assert!(
                        q.cast_ray(RVector::ZERO, Dir::Y, 4., true, &default())
                            .is_none()
                    );
                })
                .unwrap();
            }
        })
        .unwrap();
        assert_eq!(visits(w), [128, 0]);
        assert_eq!(
            take_checks(w.resource()),
            CheckCounts {
                selections: 16,
                ..default()
            }
        );
    }
}

#[test]
fn site_maintenance_worker_poll() {
    let (mut app, [a, _]) = held();
    let w = app.world_mut();
    let targets = [2., 4., 6.].map(|x| wall(w, a, x, 1.));
    let eye = caster(w, a);
    app.update();
    let w = app.world();
    assert_eq!(totals(w), (1, 0, 0, 1));
    wait_ready(w);
    let space = &w.resource::<Sites>().spaces[0];
    let k = Kind::Static as usize;
    assert_eq!(space.inputs[k].dirty.len(), targets.len());
    let before = space.trees.static_tree.bvh.nodes.as_ptr();
    check_caster(w, eye, Some(targets[0]));
    app.world_mut().resource_mut::<Jobs>().hold = false;
    for install in [true, false] {
        app.update();
        let w = app.world();
        assert_eq!(totals(w), (1, 1, 0, 0));
        let jobs = w.resource::<Jobs>();
        assert_eq!(jobs.delivered_bytes > 0, install);
        let space = &w.resource::<Sites>().spaces[0];
        assert_ne!(space.trees.static_tree.bvh.nodes.as_ptr(), before);
        assert!(space.inputs[k].dirty.is_empty());
        assert!(pending(space).is_empty());
        check_caster(w, eye, Some(targets[0]));
        for e in targets {
            bounds(w, 0, e);
        }
    }
}

#[test]
fn site_api_capacity_and_retry() {
    let (mut app, [a, _]) = held();
    let w = app.world_mut();
    let row: Vec<_> = (0..maintenance::SLOTS)
        .map(|i| wall(w, a, i as Real, 1.))
        .collect();
    app.update();
    let w = app.world_mut();
    wait_ready(w);
    assert!(available(w, a));
    let sizes = |w: &World| {
        let sites = w.resource::<Sites>();
        let s = &sites.spaces[0];
        let t = &s.trees.static_tree;
        let k = Kind::Static as usize;
        (
            t.proxies.capacity(),
            maintenance::bytes(t),
            s.inputs[k].dirty.retained_bytes(),
            s.inputs[k].revision,
            s.moves.proxies.capacity(),
            s.scratch
                .bit_vec_for_type(Kind::Static)
                .global
                .block_capacity(),
            sites.live.capacity(),
        )
    };
    let full = sizes(w);
    let time = w.resource::<Time<Physics>>().elapsed();
    let overflow = wall(w, a, 20., 1.);
    for _ in 0..3 {
        let w = app.world_mut();
        w.entity_mut(overflow).insert(slab(1.));
        assert_eq!(key(w, overflow), Key::PLACEHOLDER);
        assert_eq!(Site::error(w), Some(SiteError::Capacity(overflow)));
        app.update();
        let w = app.world_mut();
        assert!(!available(w, a));
        assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
        assert_eq!(sizes(w), full);
    }
    let w = app.world_mut();
    let old = key(w, row[3]);
    w.despawn(row[3]);
    w.flush();
    w.entity_mut(overflow).insert(slab(1.));
    w.flush();
    assert_eq!(key(w, overflow), old);
    release(&mut app);
    let w = app.world_mut();
    assert!(available(w, a));
    assert_eq!(totals(w), (1, 0, 1, 0));
    let s = &w.resource::<Sites>().spaces[0];
    assert!(s.inputs[Kind::Static as usize].dirty.contains(&old.id()));
    assert_eq!(sizes(w).0, full.0);
    bounds(w, 0, overflow);
}

#[test]
fn site_api_exhaustion_and_stale_cleanup() {
    let (mut app, [a, b]) = combined(true);
    let w = app.world_mut();
    let old = wall(w, a, 2., 1.);
    let stale = w.resource::<Sites>().live[&old];
    let peer = wall(w, b, 3., 1.);
    w.despawn(old);
    w.flush();
    a.close(w).unwrap();
    let id = Site::open(w, a.root).unwrap();
    let new = wall(w, id, 1., 1.);
    assert_eq!(key(w, new), stale.key);
    app.update();
    let w = app.world_mut();
    let before = snapshot(w);
    assert!(w.resource_mut::<Sites>().writer(old, Some(stale)).is_none());
    assert_eq!(snapshot(w), before);
    assert!(available(w, id) && available(w, b));
    for e in [peer, new] {
        w.despawn(e);
    }
    w.flush();
    id.close(w).unwrap();
    b.close(w).unwrap();
    w.resource_mut::<Sites>().generation = u64::MAX;
    assert_eq!(Site::open(w, a.root), Err(SiteError::Exhausted));
    assert!(w.resource::<Sites>().spaces.iter().all(|s| s.id.is_none()));
}

#[test]
fn site_api_local_callback_limit() {
    let (mut app, [a, b]) = combined(true);
    for i in 0..4096 {
        wall(app.world_mut(), a, ((i * 1543) % 4096) as Real, 1.);
    }
    wall(app.world_mut(), b, 1., 1.);
    for count in [4096, 4097, 4098] {
        if count > 4096 {
            wall(app.world_mut(), a, count as Real, 1.);
        }
        app.update();
        let w = app.world_mut();
        let result = w
            .run_system_once(move |mut m: MoveAndSlide| {
                [a, b].map(|s| m.at_site(s, |m| budget(m, RVector::ZERO)).unwrap())
            })
            .unwrap();
        assert_eq!(
            result,
            [if count == 4096 { Ok(4096) } else { Err(4097) }, Ok(1)]
        );
        assert_eq!(visits(w), [4, 4]);
    }
}

#[test]
fn site_api_compound_admission() {
    let mut counts = vec![];
    for n in [8, 16, 32] {
        let (mut app, [a, _]) = combined(true);
        let w = app.world_mut();
        let visits = |w: &mut World| core::mem::take(&mut w.resource_mut::<Sites>().sibling_visits);
        let body = spawn(w, (a, RigidBody::Static));
        let children: Vec<_> = (0..n)
            .map(|_| spawn(w, (OwnedBy(body), ChildOf(body), ball())))
            .collect();
        let enrollment = visits(w);
        w.entity_mut(body).insert(RigidBody::Static);
        w.flush();
        let refresh = visits(w);
        w.entity_mut(body).insert(RigidBody::Kinematic);
        w.flush();
        let migration = visits(w);
        assert!(
            children
                .iter()
                .all(|&e| key(w, e).tree_type() == Kind::Kinematic)
        );
        counts.push((n, enrollment, refresh, migration));
    }
    eprintln!("compound sibling visits {counts:?}");
    assert!(
        counts
            .iter()
            .all(|&(n, initial, refresh, migration)| initial <= n
                && refresh <= n
                && migration <= n)
    );
}

#[test]
fn site_api_compound_refused_migration() {
    for invalid in [true, false] {
        let (mut app, [a, _]) = held();
        let w = app.world_mut();
        let body = spawn(w, (a, RigidBody::Static));
        let n = maintenance::SLOTS;
        let children: Vec<_> = (0..n)
            .map(|_| spawn(w, (OwnedBy(body), ChildOf(body), ball())))
            .collect();
        let blocker = if invalid {
            w.entity_mut(children[n - 1]).remove::<OwnedBy>();
            None
        } else {
            Some(spawn(w, (a, RigidBody::Kinematic, ball())))
        };
        w.flush();
        let before = snapshot(w);
        w.resource_mut::<Sites>().sibling_visits = 0;
        w.entity_mut(body).insert(RigidBody::Kinematic);
        w.flush();
        assert_eq!(snapshot(w), before);
        let count = w.resource::<Sites>().sibling_visits;
        eprintln!("invalid sibling={invalid}, refused migration visits {count}");
        assert_eq!(count, n);
        if let Some(other) = blocker {
            assert_eq!(Site::error(w), Some(SiteError::Capacity(body)));
            w.despawn(other);
        } else {
            assert_eq!(Site::error(w), Some(SiteError::Binding(body)));
            w.entity_mut(children[n - 1]).insert(OwnedBy(body));
        }
        w.flush();
        w.entity_mut(body).insert(RigidBody::Kinematic);
        w.flush();
        assert!(
            children
                .iter()
                .all(|&e| key(w, e).tree_type() == Kind::Kinematic)
        );
    }
}

#[test]
fn site_api_distinct_overflow() {
    let (mut app, [mut a, b]) = held();
    let sizes = |w: &World| {
        let s = w.resource::<Sites>();
        let space = &s.spaces[0];
        let t = &space.trees.static_tree;
        let input = &space.inputs[Kind::Static as usize];
        (
            (s.live.len(), s.live.capacity()),
            (s.owners.len(), s.owners.capacity()),
            (
                t.proxies.len(),
                t.proxies.capacity(),
                maintenance::bytes(t),
                space.moves.proxies.capacity(),
                input.revision,
                input.dirty.retained_bytes(),
                space
                    .scratch
                    .bit_vec_for_type(Kind::Static)
                    .global
                    .block_capacity(),
            ),
        )
    };
    let mut warmed = None;
    let peer = wall(app.world_mut(), b, 0., 1.);
    for _ in 0..3 {
        let w = app.world_mut();
        let mut row: Vec<_> = (0..maintenance::SLOTS)
            .map(|i| wall(w, a, i as Real, 1.))
            .collect();
        let before = sizes(w);
        let snapshot_before = snapshot(w);
        let mut extras = vec![];
        for i in 0..64 {
            let e = wall(w, a, i as Real, 1.);
            w.entity_mut(e).insert(slab(1.));
            w.flush();
            assert_eq!(key(w, e), Key::PLACEHOLDER);
            assert_eq!(Site::error(w), Some(SiteError::Capacity(e)));
            extras.push(e);
            extras.push(spawn(w, (a, RigidBody::Static)));
            extras.push(spawn(w, (a, RigidBody::Static, ColliderDisabled, ball())));
        }
        assert!(
            extras
                .iter()
                .all(|&e| w.get::<BodySite>(e).unwrap().0 == Some(a))
        );
        eprintln!(
            "distinct overflow {before:?} -> {:?}, body bytes {}",
            sizes(w),
            size_of::<BodySite>()
        );
        assert_eq!(sizes(w), before);
        assert_eq!(snapshot(w), snapshot_before);
        // HashMap::capacity subtracts tombstones. Compare the high water
        // across retirements and require exact stability during refusal.
        let high = warmed.get_or_insert(before);
        assert!(before.0.1 <= high.0.1 && before.1.1 <= high.1.1);
        assert_eq!(before.2, high.2);
        let time = w.resource::<Time<Physics>>().elapsed();
        app.update();
        let w = app.world_mut();
        assert_eq!(w.resource::<Time<Physics>>().elapsed(), time);
        assert!(!available(w, a));
        let retry = extras.swap_remove(0);
        for e in extras {
            w.despawn(e);
        }
        let old = row.pop().unwrap();
        let hole = key(w, old);
        w.despawn(old);
        w.flush();
        w.entity_mut(retry).insert(slab(1.));
        w.flush();
        assert_eq!(key(w, retry), hole);
        row.push(retry);
        app.update();
        let w = app.world_mut();
        assert!(available(w, a) && available(w, b));
        assert!(w.resource::<Sites>().live.contains_key(&peer));
        for e in row {
            w.despawn(e);
        }
        w.flush();
        assert_eq!(sizes(w).0.0, 1);
        assert_eq!(sizes(w).1.0, 1);
        a.close(w).unwrap();
        let fresh = Site::open(w, a.root).unwrap();
        assert_ne!(fresh, a);
        a = fresh;
    }
}
