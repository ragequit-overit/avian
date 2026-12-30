use core::cell::RefCell;
use core::marker::PhantomData;

use crate::{
    collider_tree::{
        ColliderTree, ColliderTreeDiagnostics, ColliderTreeProxy, ColliderTreeProxyKey,
        ColliderTreeSystems, ColliderTreeType, ColliderTrees, ProxyId,
        tree::ColliderTreeProxyFlags,
    },
    collision::collider::{ColliderAabbMargin, EnlargedAabb},
    data_structures::bit_vec::BitVec,
    dynamics::solver::solver_body::SolverBodyIndex,
    prelude::*,
    schedule::LastPhysicsTick,
    utils::{MIN_PAR_ITER_ENTITIES, ParallelQueryForEach},
};
use bevy::{
    ecs::{
        archetype::Archetype,
        change_detection::Tick,
        component::Components,
        entity_disabling::Disabled,
        event::EntityComponentsTrigger,
        query::QueryFilter,
        system::{StaticSystemParam, SystemChangeTick, SystemParam, SystemParamItem},
    },
    platform::collections::HashMap,
    prelude::*,
};
use obvhs::aabb::Aabb;
use thread_local::ThreadLocal;

/// A plugin for updating [`ColliderTree`]s for a collider type `C`.
///
/// [`ColliderTree`]: crate::collider_tree::ColliderTree
pub(super) struct ColliderTreeUpdatePlugin<C: AnyCollider>(PhantomData<C>);

impl<C: AnyCollider> Default for ColliderTreeUpdatePlugin<C> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<C: AnyCollider> Plugin for ColliderTreeUpdatePlugin<C> {
    fn build(&self, app: &mut App) {
        // Initialize resources.
        app.init_resource::<MovedProxies>()
            .init_resource::<EnlargedProxies>()
            .init_resource::<LastDynamicKinematicAabbUpdate>();

        #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
        if app.world().contains_resource::<site_admission::Sites>() {
            Self::register_observers::<site_admission::Sites>(app);
            app.add_systems(
                PhysicsSchedule,
                (
                    update_site_aabbs::<C>.in_set(ColliderTreeSystems::UpdateAabbs),
                    (clear_site_moves, update_site_solver_aabbs::<C>)
                        .chain()
                        .after(PhysicsStepSystems::Finalize)
                        .before(PhysicsStepSystems::Last),
                ),
            );
            return;
        }

        // Add systems for updating collider AABBs before physics step.
        // This accounts for manually moved colliders.
        app.add_systems(
            PhysicsSchedule,
            update_moved_collider_aabbs::<C>
                .in_set(ColliderTreeSystems::UpdateAabbs)
                // Allowing ambiguities is required so that it's possible
                // to have multiple collision backends at the same time.
                .ambiguous_with_all(),
        );

        // Clear moved proxies and update dynamic and kinematic collider AABBs.
        app.add_systems(
            PhysicsSchedule,
            (clear_moved_proxies, update_solver_body_aabbs::<C>)
                .chain()
                .after(PhysicsStepSystems::Finalize)
                .before(PhysicsStepSystems::Last),
        );

        Self::register_observers::<Ordinary>(app);
    }
}

#[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
pub(crate) mod site_admission;

// Both the tree set and its local movement records must be selected before
// removing an old proxy, even when the replacement changes tree type.
trait Storage: 'static {
    type Trees: SystemParam + 'static;
    type Moves: SystemParam + 'static;

    // Collider inserts, including deferred ColliderOf refreshes, can
    // publish a body type change before or after its own observer runs.
    #[inline]
    fn validate_insertion(
        _: &mut SystemParamItem<Self::Trees>,
        _: Entity,
        _: impl FnOnce() -> bool,
        _: impl Fn(Entity) -> Option<ColliderTreeProxyKey>,
    ) -> bool {
        true
    }

    // A withdrawal (no replacement) can outlive the collider's owner data.
    fn select<'a>(
        trees: &'a mut SystemParamItem<Self::Trees>,
        moves: &'a mut SystemParamItem<Self::Moves>,
        collider: Entity,
        key: ColliderTreeProxyKey,
        replacement: Change<'_>,
    ) -> Option<Writer<'a, impl FnMut(ColliderTreeProxyKey, &ColliderTrees, &MovedProxies)>>;

    fn publish(
        trees: &mut SystemParamItem<Self::Trees>,
        moves: &mut SystemParamItem<Self::Moves>,
        key: Mut<ColliderTreeProxyKey>,
        kind: ColliderTreeType,
        aabb: &EnlargedAabb,
        proxy: ColliderTreeProxy,
        membership: Membership<'_>,
    ) {
        if !Self::can_publish(trees, proxy.collider, *key, kind, membership) {
            return;
        }
        if let Some(writer) = Self::select(
            trees,
            moves,
            proxy.collider,
            *key,
            Change::Publish(proxy.body, membership),
        ) {
            writer.publish(key, kind, Aabb::from(aabb.get()), proxy);
        }
    }

    fn can_publish(
        _: &mut SystemParamItem<Self::Trees>,
        _: Entity,
        _: ColliderTreeProxyKey,
        _: ColliderTreeType,
        _: Membership<'_>,
    ) -> bool {
        true
    }

    // A selector that can refuse individual bindings must check the whole
    // body before the first mutation. Ordinary storage needs no second pass.
    #[inline]
    fn validate_body(
        _: &mut SystemParamItem<Self::Trees>,
        _: Entity,
        _: &RigidBodyColliders,
        _: Membership<'_>,
        _: impl Fn(Entity) -> Option<ColliderTreeProxyKey>,
    ) -> bool {
        true
    }

    // Metadata edits need no access to movement records.
    fn proxy_mut<'a>(
        trees: &'a mut SystemParamItem<Self::Trees>,
        collider: Entity,
        key: ColliderTreeProxyKey,
        membership: Membership<'_>,
    ) -> Option<&'a mut ColliderTreeProxy>;
}

// Discard and Remove still see the old components. The transition only
// applies to its event entity, which may be a collider or its owner.
#[derive(Clone, Copy)]
enum Membership<'a> {
    Current,
    Transition {
        entity: Entity,
        old: &'a Archetype,
        next: &'a Archetype,
        components: &'a Components,
        #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
        discarded: &'a [bevy::ecs::component::ComponentId],
    },
}

impl<'a> Membership<'a> {
    fn transition(
        entity: Entity,
        trigger: &EntityComponentsTrigger<'a>,
        components: &'a Components,
    ) -> Option<Self> {
        Some(Self::Transition {
            entity,
            old: trigger.old_archetype?,
            next: trigger.new_archetype?,
            components,
            #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
            discarded: trigger.components,
        })
    }

    fn retains<T: Component>(self, target: Entity) -> bool {
        match self {
            Self::Transition {
                entity,
                next,
                components,
                ..
            } if entity == target => components
                .valid_component_id::<T>()
                .is_some_and(|id| next.contains(id)),
            _ => true,
        }
    }

    fn removed<T: Component>(self, target: Entity) -> bool {
        let Self::Transition {
            entity,
            old,
            next,
            components,
            ..
        } = self
        else {
            return false;
        };
        entity == target
            && components
                .valid_component_id::<T>()
                .is_some_and(|id| old.contains(id) && !next.contains(id))
    }

    fn surviving<T: Component>(self, target: Entity, value: Option<&T>) -> Option<&T> {
        value.filter(|_| self.retains::<T>(target))
    }

    // Withdrawal or detach handles its own proxy, independently of the
    // order in which observers for other removed components are called.
    fn edits_existing<C: AnyCollider>(self, collider: Entity) -> bool {
        self.retains::<C>(collider) && !self.removed::<ColliderOf>(collider)
    }
}

enum Change<'a> {
    // Only the multi-site selector needs to verify the proposed attachment.
    #[cfg_attr(
        not(any(feature = "parry-f32", feature = "parry-f64")),
        allow(dead_code)
    )]
    Publish(Option<Entity>, Membership<'a>),
    Withdraw,
}

struct Ordinary;

impl Storage for Ordinary {
    type Trees = ResMut<'static, ColliderTrees>;
    type Moves = ResMut<'static, MovedProxies>;

    #[inline]
    fn select<'a>(
        trees: &'a mut SystemParamItem<Self::Trees>,
        moves: &'a mut SystemParamItem<Self::Moves>,
        _: Entity,
        _: ColliderTreeProxyKey,
        _: Change<'_>,
    ) -> Option<Writer<'a, impl FnMut(ColliderTreeProxyKey, &ColliderTrees, &MovedProxies)>> {
        Some(Writer {
            trees,
            moves,
            record: |_, _: &ColliderTrees, _: &MovedProxies| {},
        })
    }

    #[inline]
    fn proxy_mut<'a>(
        trees: &'a mut SystemParamItem<Self::Trees>,
        collider: Entity,
        key: ColliderTreeProxyKey,
        _: Membership<'_>,
    ) -> Option<&'a mut ColliderTreeProxy> {
        trees.get_proxy_mut(key).filter(|p| p.collider == collider)
    }
}

struct Writer<'a, F> {
    trees: &'a mut ColliderTrees,
    moves: &'a mut MovedProxies,
    record: F,
}

impl<F: FnMut(ColliderTreeProxyKey, &ColliderTrees, &MovedProxies)> Writer<'_, F> {
    fn record(&mut self, key: ColliderTreeProxyKey) {
        (self.record)(key, self.trees, self.moves);
        #[cfg(all(test, feature = "default-collider"))]
        site_admission::trace_write(key, self.trees);
    }

    fn withdraw(&mut self, collider: Entity, key: &mut ColliderTreeProxyKey) -> bool {
        let tree = self.trees.tree_for_type_mut(key.tree_type());
        if tree
            .get_proxy(key.id())
            .is_none_or(|p| p.collider != collider)
        {
            return false;
        }
        tree.remove_proxy(key.id());
        self.moves.remove(key);
        *key = ColliderTreeProxyKey::PLACEHOLDER;
        self.record(*key);
        true
    }

    fn publish(
        mut self,
        mut key: Mut<ColliderTreeProxyKey>,
        kind: ColliderTreeType,
        aabb: Aabb,
        proxy: ColliderTreeProxy,
    ) {
        if *key != ColliderTreeProxyKey::PLACEHOLDER {
            if key.tree_type() == kind {
                let tree = self.trees.tree_for_type_mut(kind);
                let Some(old) = tree
                    .get_proxy_mut(key.id())
                    .filter(|p| p.collider == proxy.collider)
                else {
                    return;
                };
                *old = proxy;
                tree.resize_proxy_aabb(key.id(), aabb);
                self.moves.insert(*key);
                tree.moved_proxies.push(key.id());
                self.record(*key);
                return;
            }
            if !self.withdraw(proxy.collider, &mut key) {
                return;
            }
        }
        let id = self.trees.tree_for_type_mut(kind).add_proxy(aabb, proxy);
        *key = ColliderTreeProxyKey::new(id, kind);
        self.moves.insert(*key);
        self.record(*key);
    }
}

impl<C: AnyCollider> ColliderTreeUpdatePlugin<C> {
    fn register_observers<S: Storage>(app: &mut App) {
        // Initialize `ColliderAabb` for colliders.
        app.add_observer(
            |trigger: On<Add<C>>,
             mut query: Query<(
                &C,
                &Position,
                &Rotation,
                Option<&CollisionMargin>,
                &mut ColliderAabb,
                &mut EnlargedAabb,
                &mut ColliderAabbMargin,
            )>,
             narrow_phase_config: Res<NarrowPhaseConfig>,
             length_unit: Res<PhysicsLengthUnit>,
             collider_context: StaticSystemParam<C::Context>| {
                let contact_tolerance = length_unit.0 * narrow_phase_config.contact_tolerance;

                if let Ok((
                    collider,
                    pos,
                    rot,
                    collision_margin,
                    mut aabb,
                    mut enlarged_aabb,
                    mut aabb_margin,
                )) = query.get_mut(trigger.entity)
                {
                    let collision_margin = collision_margin.map_or(0.0, |m| m.0);

                    // TODO: Should we instead do this in `add_to_tree_on`?
                    // Update tight-fitting AABB.
                    let context = ColliderContext::new(trigger.entity, &*collider_context);
                    let growth = contact_tolerance + collision_margin;
                    *aabb = collider.aabb_with_context(pos.0, *rot, growth, context);

                    // Compute and cache the size-relative AABB margin for the collider.
                    let context = ColliderContext::new(trigger.entity, &*collider_context);
                    *aabb_margin = ColliderAabbMargin::from_bounding_radius(
                        collider.bounding_radius_with_context(context),
                        length_unit.0,
                    );

                    // Use the cached margin for the initial enlarged AABB.
                    enlarged_aabb.update(&aabb, aabb_margin.0);
                }
            },
        );

        // Aside from AABB updates, we need to handle the following cases:
        //
        // 1. On insert `C` or `ColliderOf`, add to new tree if not already present. Remove from old tree if present.
        // 2. On remove `C`, remove from tree.
        // 3. On remove `ColliderOf`, move to standalone tree if `C` still exists.
        // 4. On re-enable `C`, add to tree.
        // 5. On disable `C`, remove from tree.
        // 6. On replace `RigidBody`, move attached colliders to new tree.
        // 7. On add `Sensor`, set sensor proxy flag.
        // 8. On remove `Sensor`, unset sensor proxy flag.
        // 9. On insert `CollisionLayers`, update proxy layers.
        // 10. On insert `ActiveCollisionHooks`, set proxy flag.
        // 11. On replace `RigidBodyDisabled`, set/unset proxy flag.

        // Case 1
        app.add_observer(
            |event: On<Insert<(C, ColliderOf)>>,
             components: &Components,
             mut insertion: TreeInsertion<S, (With<C>, Without<ColliderDisabled>)>| {
                if S::validate_insertion(
                    &mut insertion.trees,
                    event.entity,
                    || {
                        components
                            .valid_component_id::<C>()
                            .is_some_and(|id| event.trigger().components.contains(&id))
                    },
                    |e| insertion.collider_query.get(e).ok().map(|data| *data.2),
                ) {
                    insertion.add(event.entity, Membership::Current);
                }
            },
        );

        // Case 2
        app.add_observer(remove_from_tree_on::<S, Remove<C>, Allow<Disabled>>);

        // Cases 3 and 4. One removal bundle can both detach and reenable.
        // Case 2 alone handles a collider leaving in the same operation.
        app.add_observer(
            |event: On<Remove<(ColliderOf, Disabled, ColliderDisabled)>>,
             components: &Components,
             mut insertion: TreeInsertion<S, Allow<Disabled>>| {
                let entity = event.entity;
                let Some(remaining) = Membership::transition(entity, event.trigger(), components)
                else {
                    return;
                };
                if remaining.retains::<C>(entity)
                    && !remaining.retains::<Disabled>(entity)
                    && !remaining.retains::<ColliderDisabled>(entity)
                    && remaining.retains::<ColliderTreeProxyKey>(entity)
                    && remaining.retains::<EnlargedAabb>(entity)
                {
                    insertion.add(entity, remaining);
                }
            },
        );

        // Case 5. Either marker withdraws the proxy. A second marker
        // finds the placeholder and has nothing left to withdraw.
        app.add_observer(
            remove_from_tree_on::<S, Add<(Disabled, ColliderDisabled)>, Allow<Disabled>>,
        );

        // Case 6
        app.add_observer(
            |trigger: On<Insert<RigidBody>>,
             body_query: Query<(&RigidBody, &RigidBodyColliders, Has<RigidBodyDisabled>)>,
             mut collider_query: Query<
                (
                    &EnlargedAabb,
                    &mut ColliderTreeProxyKey,
                    Option<&CollisionLayers>,
                    Has<Sensor>,
                    Has<CollisionEventsEnabled>,
                    Option<&ActiveCollisionHooks>,
                ),
                Without<ColliderDisabled>,
            >,
             mut trees: StaticSystemParam<S::Trees>,
             mut moved_proxies: StaticSystemParam<S::Moves>| {
                let entity = trigger.entity;

                let Ok((new_rb, body_colliders, is_body_disabled)) = body_query.get(entity) else {
                    return;
                };

                if !S::validate_body(
                    &mut trees,
                    entity,
                    body_colliders,
                    Membership::Current,
                    |e| collider_query.get(e).ok().map(|data| *data.1),
                ) {
                    return;
                }

                for collider_entity in body_colliders.iter() {
                    let Ok((
                        enlarged_aabb,
                        proxy_key,
                        layers,
                        is_sensor,
                        has_contact_events,
                        active_hooks,
                    )) = collider_query.get_mut(collider_entity)
                    else {
                        continue;
                    };

                    let new_tree_type = ColliderTreeType::from_body(Some(*new_rb));

                    // Case 1 may already have migrated the body's own collider
                    // in this bundle. Its siblings still need this pass.
                    if *proxy_key == ColliderTreeProxyKey::PLACEHOLDER
                        || new_tree_type == proxy_key.tree_type()
                    {
                        continue;
                    }
                    let proxy = ColliderTreeProxy {
                        collider: collider_entity,
                        body: Some(entity),
                        layers: layers.copied().unwrap_or_default(),
                        flags: ColliderTreeProxyFlags::new(
                            is_sensor,
                            is_body_disabled,
                            has_contact_events,
                            active_hooks.copied().unwrap_or_default(),
                        ),
                    };

                    S::publish(
                        &mut trees,
                        &mut moved_proxies,
                        proxy_key,
                        new_tree_type,
                        enlarged_aabb,
                        proxy,
                        Membership::Current,
                    );
                }
            },
        );

        // Case 7
        app.add_observer(
            |trigger: On<Add<Sensor>>,
             mut collider_query: Query<&ColliderTreeProxyKey, Without<ColliderDisabled>>,
             mut trees: StaticSystemParam<S::Trees>| {
                let entity = trigger.entity;

                let Ok(proxy_key) = collider_query.get_mut(entity) else {
                    return;
                };

                // Set sensor flag.
                if let Some(proxy) =
                    S::proxy_mut(&mut trees, entity, *proxy_key, Membership::Current)
                {
                    proxy.flags.insert(ColliderTreeProxyFlags::SENSOR);
                }
            },
        );

        // Case 8
        app.add_observer(
            |trigger: On<Remove<Sensor>>,
             components: &Components,
             mut collider_query: Query<&ColliderTreeProxyKey, Without<ColliderDisabled>>,
             mut trees: StaticSystemParam<S::Trees>| {
                let entity = trigger.entity;
                let Some(remaining) = Membership::transition(entity, trigger.trigger(), components)
                else {
                    return;
                };
                if !remaining.edits_existing::<C>(entity) {
                    return;
                }

                let Ok(proxy_key) = collider_query.get_mut(entity) else {
                    return;
                };

                // Unset sensor flag.
                if let Some(proxy) = S::proxy_mut(&mut trees, entity, *proxy_key, remaining) {
                    proxy.flags.remove(ColliderTreeProxyFlags::SENSOR);
                }
            },
        );

        // Case 9
        app.add_observer(
            |trigger: On<Insert<CollisionLayers>>,
             mut collider_query: Query<
                (&ColliderTreeProxyKey, Option<&CollisionLayers>),
                Without<ColliderDisabled>,
            >,
             mut trees: StaticSystemParam<S::Trees>| {
                let entity = trigger.entity;

                let Ok((proxy_key, layers)) = collider_query.get_mut(entity) else {
                    return;
                };

                // Update layers.
                if let Some(proxy) =
                    S::proxy_mut(&mut trees, entity, *proxy_key, Membership::Current)
                {
                    proxy.layers = layers.copied().unwrap_or_default();
                }
            },
        );

        // Case 10
        app.add_observer(
            |trigger: On<Insert<ActiveCollisionHooks>>,
             mut collider_query: Query<
                (&ColliderTreeProxyKey, Option<&ActiveCollisionHooks>),
                Without<ColliderDisabled>,
            >,
             mut trees: StaticSystemParam<S::Trees>| {
                let entity = trigger.entity;

                let Ok((proxy_key, active_hooks)) = collider_query.get_mut(entity) else {
                    return;
                };

                // Update active hooks flags.
                if let Some(proxy) =
                    S::proxy_mut(&mut trees, entity, *proxy_key, Membership::Current)
                {
                    proxy.flags.set(
                        ColliderTreeProxyFlags::CUSTOM_FILTER,
                        active_hooks
                            .is_some_and(|h| h.contains(ActiveCollisionHooks::FILTER_PAIRS)),
                    );
                }
            },
        );

        // Case 11
        app.add_observer(
            |trigger: On<Discard<RigidBodyDisabled>>,
             components: &Components,
             body_query: Query<(&RigidBodyColliders, Has<RigidBodyDisabled>)>,
             mut collider_query: Query<&ColliderTreeProxyKey, Without<ColliderDisabled>>,
             mut trees: StaticSystemParam<S::Trees>| {
                let entity = trigger.entity;
                let Some(remaining) = Membership::transition(entity, trigger.trigger(), components)
                else {
                    return;
                };

                let Ok((body_colliders, is_body_disabled)) = body_query.get(entity) else {
                    return;
                };

                if !S::validate_body(&mut trees, entity, body_colliders, remaining, |e| {
                    collider_query.get(e).ok().copied()
                }) {
                    return;
                }

                for collider_entity in body_colliders.iter() {
                    if !remaining.edits_existing::<C>(collider_entity) {
                        continue;
                    }
                    let Ok(proxy_key) = collider_query.get_mut(collider_entity) else {
                        continue;
                    };

                    // Update body disabled flag.
                    if let Some(proxy) =
                        S::proxy_mut(&mut trees, collider_entity, *proxy_key, remaining)
                    {
                        proxy
                            .flags
                            .set(ColliderTreeProxyFlags::BODY_DISABLED, is_body_disabled);
                    }
                }
            },
        );
    }
}

#[derive(SystemParam)]
struct TreeInsertion<'w, 's, S: Storage, F: QueryFilter + 'static> {
    body_query: Query<'w, 's, (&'static RigidBody, Has<RigidBodyDisabled>), Allow<Disabled>>,
    collider_query: Query<
        'w,
        's,
        (
            Option<&'static ColliderOf>,
            &'static EnlargedAabb,
            &'static mut ColliderTreeProxyKey,
            Option<&'static CollisionLayers>,
            Has<Sensor>,
            Has<CollisionEventsEnabled>,
            Option<&'static ActiveCollisionHooks>,
            Has<RigidBody>,
        ),
        F,
    >,
    trees: StaticSystemParam<'w, 's, <S as Storage>::Trees>,
    moved_proxies: StaticSystemParam<'w, 's, <S as Storage>::Moves>,
}

impl<S: Storage, F: QueryFilter + 'static> TreeInsertion<'_, '_, S, F> {
    fn add(&mut self, entity: Entity, membership: Membership<'_>) {
        let Ok((
            collider_of,
            enlarged_aabb,
            proxy_key,
            layers,
            is_sensor,
            has_contact_events,
            active_hooks,
            is_body,
        )) = self.collider_query.get_mut(entity)
        else {
            return;
        };

        // Detach alone cannot readmit an already withdrawn collider.
        if *proxy_key == ColliderTreeProxyKey::PLACEHOLDER
            && membership.removed::<ColliderOf>(entity)
            && !membership.removed::<Disabled>(entity)
            && !membership.removed::<ColliderDisabled>(entity)
        {
            return;
        }

        let is_body = is_body && membership.retains::<RigidBody>(entity);
        let collider_of = membership
            .surviving(entity, collider_of)
            .filter(|c| membership.retains::<RigidBody>(c.body));

        // If the collider is on the same entity as a rigid body but does not have `ColliderOf` yet,
        // it is about to be inserted by the `ColliderHierarchyPlugin`. Adding it to the standalone tree
        // here would just be undone, so we wait for the `ColliderOf` insertion instead.
        if is_body && collider_of.is_none() && *proxy_key == ColliderTreeProxyKey::PLACEHOLDER {
            return;
        }

        let body = collider_of.map(|c| c.body);
        let (tree_type, is_body_disabled) =
            if let Some(Ok((rb, disabled))) = body.map(|b| self.body_query.get(b)) {
                (ColliderTreeType::from_body(Some(*rb)), disabled)
            } else {
                (ColliderTreeType::Standalone, false)
            };

        let proxy = ColliderTreeProxy {
            collider: entity,
            body,
            layers: membership
                .surviving(entity, layers)
                .copied()
                .unwrap_or_default(),
            flags: ColliderTreeProxyFlags::new(
                is_sensor && membership.retains::<Sensor>(entity),
                is_body_disabled
                    && body.is_some_and(|b| membership.retains::<RigidBodyDisabled>(b)),
                has_contact_events && membership.retains::<CollisionEventsEnabled>(entity),
                membership
                    .surviving(entity, active_hooks)
                    .copied()
                    .unwrap_or_default(),
            ),
        };

        S::publish(
            &mut self.trees,
            &mut self.moved_proxies,
            proxy_key,
            tree_type,
            enlarged_aabb,
            proxy,
            membership,
        );
    }
}

/// Removes a collider from its collider tree when the event `E` is triggered.
fn remove_from_tree_on<S: Storage, E: EventPattern<Event: EntityEvent>, F: QueryFilter>(
    trigger: On<E>,
    mut collider_query: Query<&mut ColliderTreeProxyKey, F>,
    mut trees: StaticSystemParam<S::Trees>,
    mut moved_proxies: StaticSystemParam<S::Moves>,
) {
    let entity = trigger.event_target();

    let Ok(mut proxy_key) = collider_query.get_mut(entity) else {
        return;
    };

    if *proxy_key == ColliderTreeProxyKey::PLACEHOLDER {
        return;
    }

    if let Some(mut writer) = S::select(
        &mut trees,
        &mut moved_proxies,
        entity,
        *proxy_key,
        Change::Withdraw,
    ) {
        writer.withdraw(entity, &mut proxy_key);
    }
}

/// A resource for tracking the last system change tick
/// when dynamic or kinematic collider AABBs were updated.
#[derive(Resource, Default)]
struct LastDynamicKinematicAabbUpdate(Tick);

/// A resource for tracking moved proxies.
///
/// Moved proxies are those whose [`ColliderAabb`] has moved outside of their
/// previous [`EnlargedAabb`], or whose collider has been added to a [`ColliderTree`].
///
/// [`ColliderTree`]: crate::collider_tree::ColliderTree
#[derive(Resource, Default, Clone)]
pub struct MovedProxies {
    /// A vector of moved proxy keys.
    proxies: Vec<ColliderTreeProxyKey>,
    /// Maps a moved proxy key to its index in `proxies`.
    indices: HashMap<ColliderTreeProxyKey, u32>,
}

impl MovedProxies {
    /// Returns the keys of the moved proxies.
    ///
    /// The order of the keys is the order in which they were inserted.
    #[inline]
    pub fn proxies(&self) -> &[ColliderTreeProxyKey] {
        &self.proxies
    }

    /// Returns `true` if the proxy with the given key has moved.
    #[inline]
    pub fn contains(&self, proxy_key: ColliderTreeProxyKey) -> bool {
        self.indices.contains_key(&proxy_key)
    }

    /// Inserts a moved proxy key.
    ///
    /// Returns `true` if the proxy key was not already present.
    #[inline]
    pub fn insert(&mut self, proxy_key: ColliderTreeProxyKey) -> bool {
        let index = self.proxies.len() as u32;
        if self.indices.try_insert(proxy_key, index).is_ok() {
            self.proxies.push(proxy_key);
            true
        } else {
            false
        }
    }

    /// Removes a moved proxy key. This may change the order of the remaining keys.
    ///
    /// If the proxy key is not present, nothing happens.
    #[inline]
    pub fn remove(&mut self, proxy_key: &ColliderTreeProxyKey) {
        let Some(index) = self.indices.remove(proxy_key) else {
            return;
        };

        let index = index as usize;
        self.proxies.swap_remove(index);

        // The key that was swapped into the removed slot needs its index updated.
        if let Some(swapped) = self.proxies.get(index) {
            self.indices.insert(*swapped, index as u32);
        }
    }

    /// Clears the moved proxies.
    #[inline]
    pub fn clear(&mut self) {
        self.proxies.clear();
        self.indices.clear();
    }
}

/// Bit vectors for tracking dynamic and kinematic proxies whose
/// [`ColliderAabb`] has moved outside of the previous [`EnlargedAabb`].
///
/// Set bits indicate [`ProxyId`]s of moved proxies.
#[derive(Resource, Default)]
pub struct EnlargedProxies {
    // Note: Box2D indexes by shape ID, so it only needs one bit vector.
    //       In our case, we would instead index by entity ID, but this would
    //       require a potentially huge and very sparse bit vector since not
    //       all entities are colliders. So we use separate bit vectors for
    //       different proxy types, and index by proxy ID instead.
    dynamic_proxies: EnlargedProxiesBitVec,
    kinematic_proxies: EnlargedProxiesBitVec,
    static_proxies: EnlargedProxiesBitVec,
    standalone_proxies: EnlargedProxiesBitVec,
}

impl EnlargedProxies {
    #[inline]
    fn mark(&self, trees: &ColliderTrees, key: ColliderTreeProxyKey) {
        let kind = key.tree_type();
        self.bit_vec_for_type(kind)
            .thread_local
            .get_or(|| {
                let capacity = trees.tree_for_type(kind).proxies.capacity();
                let mut bits = BitVec::new(capacity);
                bits.set_bit_count_and_clear(capacity);
                RefCell::new(bits)
            })
            .borrow_mut()
            .set(key.id().index());
    }

    /// Returns the bit vector for the given [`ColliderTreeType`].
    #[inline]
    pub const fn bit_vec_for_type(&self, tree_type: ColliderTreeType) -> &EnlargedProxiesBitVec {
        match tree_type {
            ColliderTreeType::Dynamic => &self.dynamic_proxies,
            ColliderTreeType::Kinematic => &self.kinematic_proxies,
            ColliderTreeType::Static => &self.static_proxies,
            ColliderTreeType::Standalone => &self.standalone_proxies,
        }
    }

    /// Returns a mutable reference to the bit vector for the given [`ColliderTreeType`].
    #[inline]
    pub fn bit_vec_for_type_mut(
        &mut self,
        tree_type: ColliderTreeType,
    ) -> &mut EnlargedProxiesBitVec {
        match tree_type {
            ColliderTreeType::Dynamic => &mut self.dynamic_proxies,
            ColliderTreeType::Kinematic => &mut self.kinematic_proxies,
            ColliderTreeType::Static => &mut self.static_proxies,
            ColliderTreeType::Standalone => &mut self.standalone_proxies,
        }
    }
}

/// Bit vectors for tracking proxies whose [`ColliderAabb`] has moved outside of the previous [`EnlargedAabb`].
///
/// Set bits indicate [`ProxyId`]s of moved proxies.
///
/// [`ProxyId`]: crate::collider_tree::ProxyId
// TODO: We have a few of these now. We should maybe abstract this into a reusable structure.
#[derive(Default)]
pub struct EnlargedProxiesBitVec {
    global: BitVec,
    thread_local: ThreadLocal<RefCell<BitVec>>,
}

impl EnlargedProxiesBitVec {
    /// Clears the enlarged proxies and sets the capacity of the internal structures.
    #[inline]
    pub fn clear_and_set_capacity(&mut self, capacity: usize) {
        self.global.set_bit_count_and_clear(capacity);
        self.thread_local.iter_mut().for_each(|context| {
            let bit_vec_mut = &mut context.borrow_mut();
            bit_vec_mut.set_bit_count_and_clear(capacity);
        });
    }

    /// Combines the thread-local enlarged proxy bit vectors into the global one.
    #[inline]
    pub fn combine_thread_local(&mut self) {
        self.thread_local.iter_mut().for_each(|context| {
            let thread_local = context.borrow();
            self.global.or(&thread_local);
        });
    }
}

// The parallel pass borrows only the selected trees and scratch. Combine
// and refit with the very same movement list once all workers have joined.
enum UpdateBatch<'a> {
    Single(
        &'a mut ColliderTrees,
        &'a mut MovedProxies,
        &'a mut EnlargedProxies,
    ),
    #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
    Sites(site_admission::routing::Batch<'a>),
}

impl<'a> UpdateBatch<'a> {
    #[inline]
    fn each(
        &mut self,
        mut f: impl FnMut(&mut ColliderTrees, &mut MovedProxies, &mut EnlargedProxies),
    ) {
        match self {
            Self::Single(t, m, e) => f(t, m, e),
            #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
            Self::Sites(batch) => batch.each(f),
        }
    }

    fn prepare(&mut self, kinds: &[ColliderTreeType]) {
        self.each(|trees, _, scratch| {
            for &kind in kinds {
                scratch
                    .bit_vec_for_type_mut(kind)
                    .clear_and_set_capacity(trees.tree_for_type(kind).proxies.capacity());
            }
        });
    }

    #[inline]
    fn select(
        &self,
        _entity: Entity,
        _key: ColliderTreeProxyKey,
    ) -> Option<(&ColliderTrees, &EnlargedProxies, bool)> {
        match self {
            Self::Single(t, _, e) => Some((t, e, false)),
            #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
            Self::Sites(batch) => batch.select(_entity, _key),
        }
    }

    fn refit(
        &mut self,
        kinds: &[ColliderTreeType],
        aabbs: &Query<&EnlargedAabb, Without<ColliderDisabled>>,
    ) {
        self.each(|trees, moves, scratch| {
            for &kind in kinds {
                update_tree_for_moved_proxies(
                    kind,
                    trees.tree_for_type_mut(kind),
                    scratch.bit_vec_for_type_mut(kind),
                    aabbs,
                    moves,
                );
            }
        });
        #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
        if let Self::Sites(batch) = self {
            batch.finish(kinds);
        }
    }
}

type SolverBodiesQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Position,
        &'static ComputedCenterOfMass,
        &'static LinearVelocity,
        &'static AngularVelocity,
        &'static RigidBodyColliders,
        Option<&'static SpeculativeCcd>,
    ),
    With<SolverBodyIndex>,
>;
type SolverCollidersQuery<'w, 's, C> = ParamSet<
    'w,
    's,
    (
        Query<
            'static,
            'static,
            (
                Ref<'static, C>,
                &'static mut ColliderAabb,
                &'static mut EnlargedAabb,
                &'static mut ColliderAabbMargin,
                &'static ColliderTreeProxyKey,
                &'static Position,
                &'static Rotation,
                Option<&'static CollisionMargin>,
            ),
            Without<ColliderDisabled>,
        >,
        Query<'static, 'static, &'static EnlargedAabb, Without<ColliderDisabled>>,
    ),
>;
type MovedCollidersQuery<'w, 's, C> = ParamSet<
    'w,
    's,
    (
        Query<
            'static,
            'static,
            (
                Entity,
                Ref<'static, Position>,
                Ref<'static, Rotation>,
                &'static mut ColliderAabb,
                &'static mut EnlargedAabb,
                &'static mut ColliderAabbMargin,
                Ref<'static, C>,
                Option<&'static CollisionMargin>,
                &'static ColliderTreeProxyKey,
            ),
            Without<ColliderDisabled>,
        >,
        Query<'static, 'static, &'static EnlargedAabb, Without<ColliderDisabled>>,
    ),
>;

type SpeculativeMotion<'a> = (
    &'a Position,
    &'a ComputedCenterOfMass,
    &'a LinearVelocity,
    &'a AngularVelocity,
    &'a SpeculativeCcd,
);

#[inline]
fn collider_aabb<C: AnyCollider>(
    collider: &C,
    pos: &Position,
    rot: &Rotation,
    growth: f32,
    context: ColliderContext<C::Context>,
    motion: Option<(SpeculativeMotion<'_>, f32)>,
) -> ColliderAabb {
    if let Some(((rb_pos, center_of_mass, lin_vel, ang_vel, speculative), delta_secs)) = motion {
        let max_distance = speculative.max_distance;
        // Opt-in velocity-expanded AABB: sweep the collider from its current pose to
        // where it would be next frame, so the broad phase and swept CCD can predict
        // contacts ahead. Note that this is only really needed by CCD for cases like
        // two fast-moving objects coming into contact from different directions,
        // because with tight AABBs, sweeping the shapes would not find any AABB intersection.

        // Velocity of this collider. For off-center (child) colliders on a rotating
        // body, the collider orbits the center of mass, which adds to its velocity.
        let offset = (pos.0 - rb_pos.0).f32() - center_of_mass.0;
        #[cfg(feature = "2d")]
        let vel = lin_vel.0 + Vec2::new(-ang_vel.0 * offset.y, ang_vel.0 * offset.x);
        #[cfg(feature = "3d")]
        let vel = lin_vel.0 + ang_vel.0.cross(offset);

        // Expand the AABB along the velocity, but no further than the speculative margin.
        let movement = (vel * delta_secs).clamp_length_max(max_distance);

        #[cfg(feature = "2d")]
        let end_rot = *rot * Rotation::radians(ang_vel.0 * delta_secs);
        #[cfg(feature = "3d")]
        let end_rot = (Quat::from_scaled_axis(ang_vel.0 * delta_secs) * rot.0).fast_renormalize();

        collider.swept_aabb_with_context(
            pos.0,
            *rot,
            pos.0 + movement.real(),
            end_rot,
            growth,
            context,
        )
    } else {
        collider.aabb_with_context(pos.0, *rot, growth, context)
    }
}

/// Updates the AABBs of the colliders of each [`SolverBody`] (awake dynamic and kinematic bodies)
/// after the physics step.
///
/// [`SolverBody`]: crate::dynamics::solver::solver_body::SolverBody
// TODO: Once dynamic an kinematic bodies have their own marker components,
//       we should use those instead of `SolverBody`. Solver bodies should
//       be an implementation detail of the solver.
fn update_solver_body_aabbs<C: AnyCollider>(
    body_query: SolverBodiesQuery,
    colliders: SolverCollidersQuery<C>,
    narrow_phase_config: Res<NarrowPhaseConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    time: Res<Time>,
    trees: ResMut<ColliderTrees>,
    moved_proxies: ResMut<MovedProxies>,
    enlarged_proxies: ResMut<EnlargedProxies>,
    collider_context: StaticSystemParam<C::Context>,
    diagnostics: ResMut<ColliderTreeDiagnostics>,
    last_tick: ResMut<LastDynamicKinematicAabbUpdate>,
    system_tick: SystemChangeTick,
) {
    update_solver_body_aabbs_impl::<C>(
        body_query,
        colliders,
        narrow_phase_config,
        length_unit,
        time,
        UpdateBatch::Single(
            trees.into_inner(),
            moved_proxies.into_inner(),
            enlarged_proxies.into_inner(),
        ),
        collider_context,
        diagnostics,
        last_tick,
        system_tick,
    );
}
#[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
fn update_site_solver_aabbs<C: AnyCollider>(
    body_query: SolverBodiesQuery,
    colliders: SolverCollidersQuery<C>,
    narrow_phase_config: Res<NarrowPhaseConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    time: Res<Time>,
    sites: site_admission::routing::Writes,
    collider_context: StaticSystemParam<C::Context>,
    diagnostics: ResMut<ColliderTreeDiagnostics>,
    last_tick: ResMut<LastDynamicKinematicAabbUpdate>,
    system_tick: SystemChangeTick,
) {
    update_solver_body_aabbs_impl::<C>(
        body_query,
        colliders,
        narrow_phase_config,
        length_unit,
        time,
        UpdateBatch::Sites(sites.begin(true)),
        collider_context,
        diagnostics,
        last_tick,
        system_tick,
    );
}
fn update_solver_body_aabbs_impl<C: AnyCollider>(
    body_query: SolverBodiesQuery,
    mut colliders: SolverCollidersQuery<C>,
    narrow_phase_config: Res<NarrowPhaseConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    time: Res<Time>,
    mut batch: UpdateBatch,
    collider_context: StaticSystemParam<C::Context>,
    mut diagnostics: ResMut<ColliderTreeDiagnostics>,
    mut last_tick: ResMut<LastDynamicKinematicAabbUpdate>,
    system_tick: SystemChangeTick,
) {
    let start = crate::utils::Instant::now();

    let this_run = system_tick.this_run();

    let kinds = &[ColliderTreeType::Dynamic, ColliderTreeType::Kinematic];
    batch.prepare(kinds);

    // A small, fixed contact tolerance is added to each AABB so the narrow phase
    // can predict slightly separated contacts.
    let contact_tolerance = length_unit.0 * narrow_phase_config.contact_tolerance;

    let delta_secs = time.delta_secs();

    let collider_query = colliders.p0();

    body_query.par_for_each(
        MIN_PAR_ITER_ENTITIES,
        |(rb_pos, center_of_mass, lin_vel, ang_vel, body_colliders, speculative_ccd)| {
            for collider_entity in body_colliders.iter() {
                let Ok((
                    collider,
                    mut aabb,
                    mut enlarged_aabb,
                    mut aabb_margin,
                    proxy_key,
                    pos,
                    rot,
                    collision_margin,
                )) = (unsafe { collider_query.get_unchecked(collider_entity) })
                else {
                    continue;
                };

                let Some((trees, scratch, _)) = batch.select(collider_entity, *proxy_key) else {
                    continue;
                };
                let collision_margin = collision_margin.map_or(0.0, |margin| margin.0);

                let context = ColliderContext::new(collider_entity, &*collider_context);
                let growth = contact_tolerance + collision_margin;

                let motion = speculative_ccd
                    .map(|ccd| ((rb_pos, center_of_mass, lin_vel, ang_vel, ccd), delta_secs));
                *aabb = collider_aabb(&*collider, pos, rot, growth, context, motion);

                // Recompute the cached AABB margin if the collider shape changed.
                if collider.is_changed() {
                    let context = ColliderContext::new(collider_entity, &*collider_context);
                    *aabb_margin = ColliderAabbMargin::from_bounding_radius(
                        collider.bounding_radius_with_context(context),
                        length_unit.0,
                    );
                }

                // Solver bodies are always dynamic or kinematic, so they use the size-relative
                // AABB margin to allow some movement without triggering tree updates.
                let moved = enlarged_aabb.update(&aabb, aabb_margin.0);

                if moved {
                    debug_assert!(proxy_key.is_dynamic() || proxy_key.is_kinematic());
                    scratch.mark(trees, *proxy_key);
                }
            }
        },
    );

    // Update the AABBs of moved proxies in the dynamic and kinematic trees.
    batch.refit(kinds, &colliders.p1());

    // Update the last update tick.
    // TODO: Remove this
    last_tick.0 = this_run;

    diagnostics.update += start.elapsed();
}

/// Updates the AABBs of colliders that have been manually moved after the previous physics step.
pub fn update_moved_collider_aabbs<C: AnyCollider>(
    colliders: MovedCollidersQuery<C>,
    narrow_phase_config: Res<NarrowPhaseConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    trees: ResMut<ColliderTrees>,
    moved_proxies: ResMut<MovedProxies>,
    enlarged_proxies: ResMut<EnlargedProxies>,
    collider_context: StaticSystemParam<C::Context>,
    diagnostics: ResMut<ColliderTreeDiagnostics>,
    last_tick: Res<LastPhysicsTick>,
    system_tick: SystemChangeTick,
) {
    update_moved_collider_aabbs_impl::<C>(
        colliders,
        narrow_phase_config,
        length_unit,
        UpdateBatch::Single(
            trees.into_inner(),
            moved_proxies.into_inner(),
            enlarged_proxies.into_inner(),
        ),
        #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
        None,
        collider_context,
        diagnostics,
        last_tick,
        system_tick,
    );
}
#[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
fn update_site_aabbs<C: AnyCollider>(
    colliders: MovedCollidersQuery<C>,
    narrow_phase_config: Res<NarrowPhaseConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    sites: site_admission::routing::Writes,
    recovery: site_admission::routing::Recovery,
    collider_context: StaticSystemParam<C::Context>,
    diagnostics: ResMut<ColliderTreeDiagnostics>,
    last_tick: Res<LastPhysicsTick>,
    system_tick: SystemChangeTick,
) {
    update_moved_collider_aabbs_impl::<C>(
        colliders,
        narrow_phase_config,
        length_unit,
        UpdateBatch::Sites(sites.begin(false)),
        Some(recovery),
        collider_context,
        diagnostics,
        last_tick,
        system_tick,
    );
}
fn update_moved_collider_aabbs_impl<C: AnyCollider>(
    mut colliders: MovedCollidersQuery<C>,
    narrow_phase_config: Res<NarrowPhaseConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    mut batch: UpdateBatch,
    #[cfg(any(feature = "parry-f32", feature = "parry-f64"))] recovery: Option<
        site_admission::routing::Recovery,
    >,
    collider_context: StaticSystemParam<C::Context>,
    mut diagnostics: ResMut<ColliderTreeDiagnostics>,
    last_tick: Res<LastPhysicsTick>,
    system_tick: SystemChangeTick,
) {
    let start = crate::utils::Instant::now();

    let this_run = system_tick.this_run();

    let kinds = &ColliderTreeType::ALL;
    batch.prepare(kinds);

    // A small, fixed contact tolerance is added to each AABB so the narrow phase
    // can predict slightly separated contacts.
    let contact_tolerance = length_unit.0 * narrow_phase_config.contact_tolerance;

    // TODO: This doesn't do velocity-based enlargement like the dynamic/kinematic AABB update.
    //       We should overall rework CCD to not rely on velocity-based AABB enlargement for all bodies.
    // TODO: par-iter over all colliders, check if they have actually changed since the `LastPhysicsTick`
    let mut collider_query = colliders.p0();
    collider_query.par_for_each_mut(
        MIN_PAR_ITER_ENTITIES,
        |(
            entity,
            pos,
            rot,
            mut aabb,
            mut enlarged_aabb,
            mut aabb_margin,
            collider,
            collision_margin,
            proxy_key,
        )| {
            let Some((trees, scratch, retry)) = batch.select(entity, *proxy_key) else {
                return;
            };
            // Skip if the collider's AABB can't have changed since the last physics tick.
            let collider_changed =
                retry || collider.last_changed().is_newer_than(last_tick.0, this_run);
            if !pos.last_changed().is_newer_than(last_tick.0, this_run)
                && !rot.last_changed().is_newer_than(last_tick.0, this_run)
                && !collider_changed
            {
                return;
            }

            let collision_margin = collision_margin.map_or(0.0, |margin| margin.0);

            // Update tight-fitting AABB.
            let context = ColliderContext::new(entity, &*collider_context);
            let growth = contact_tolerance + collision_margin;
            #[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
            let motion = if retry {
                recovery.as_ref().and_then(|r| r.motion(entity))
            } else {
                None
            };
            #[cfg(not(any(feature = "parry-f32", feature = "parry-f64")))]
            let motion = None;
            *aabb = collider_aabb(&*collider, &pos, &rot, growth, context, motion);

            // Recompute the cached AABB margin if the collider shape changed.
            if collider_changed {
                let context = ColliderContext::new(entity, &*collider_context);
                *aabb_margin = ColliderAabbMargin::from_bounding_radius(
                    collider.bounding_radius_with_context(context),
                    length_unit.0,
                );
            }

            // Dynamic and kinematic colliders use the size-relative AABB margin, while static and
            // standalone colliders only use the smaller contact tolerance to keep their AABBs tight.
            let margin = match proxy_key.tree_type() {
                ColliderTreeType::Dynamic | ColliderTreeType::Kinematic => aabb_margin.0,
                ColliderTreeType::Static | ColliderTreeType::Standalone => contact_tolerance,
            };

            // Try to update the enlarged AABB, and if it changed, mark the proxy as moved.
            let moved = enlarged_aabb.update(&aabb, margin);

            if moved {
                scratch.mark(trees, *proxy_key);
            }
        },
    );

    // Reinsert moved proxies in each tree.
    batch.refit(kinds, &colliders.p1());

    diagnostics.update += start.elapsed();
}

/// Applies the [`EnlargedAabb`]s of the proxies flagged in `bit_vec` to the tree,
/// and refits the BVH to account for the changes.
fn update_tree_for_moved_proxies(
    tree_type: ColliderTreeType,
    tree: &mut ColliderTree,
    bit_vec: &mut EnlargedProxiesBitVec,
    aabb_query: &Query<&EnlargedAabb, Without<ColliderDisabled>>,
    moved_proxies: &mut MovedProxies,
) {
    tree.bvh.init_primitives_to_nodes_if_uninit();
    bit_vec.combine_thread_local();

    let moved_count = bit_vec.global.count_ones();
    if moved_count == 0 {
        return;
    }
    let moved_ratio = moved_count as f32 / tree.proxies.len().max(1) as f32;

    // For a small number of moved proxies, it's more efficient to refit up from just those leaves.
    // Otherwise, it's better to refit the entire tree once after updating all moved proxies.
    //
    // The crossover depends on whether the BVH nodes are currently ordered with children after parents.
    // If they are, `refit_all` is significantly cheaper. This is the case after full rebuilds.
    let full_refit_threshold = if tree.bvh.children_are_ordered_after_parents {
        0.06
    } else {
        0.3
    };

    if moved_ratio < full_refit_threshold {
        update_tree(
            tree_type,
            tree,
            &bit_vec.global,
            aabb_query,
            moved_proxies,
            |tree, proxy_id, enlarged_aabb| {
                tree.resize_proxy_aabb(proxy_id, enlarged_aabb);
            },
        );
    } else {
        update_tree(
            tree_type,
            tree,
            &bit_vec.global,
            aabb_query,
            moved_proxies,
            |tree, proxy_id, enlarged_aabb| {
                tree.set_proxy_aabb(proxy_id, enlarged_aabb);
            },
        );
        tree.refit_all();
    }
}

/// Updates the collider tree for the moved proxies indicated in the given bit vector.
fn update_tree(
    tree_type: ColliderTreeType,
    tree: &mut ColliderTree,
    bit_vec: &BitVec,
    aabbs: &Query<&EnlargedAabb, Without<ColliderDisabled>>,
    moved_proxies: &mut MovedProxies,
    update_proxy_fn: impl Fn(&mut ColliderTree, ProxyId, Aabb),
) {
    for (i, mut bits) in bit_vec.blocks().enumerate() {
        while bits != 0 {
            let trailing_zeros = bits.trailing_zeros();
            let proxy_id = ProxyId::new(i as u32 * 64 + trailing_zeros);
            let proxy = &mut tree.proxies[proxy_id.index()];
            let entity = proxy.collider;

            let enlarged_aabb = aabbs.get(entity).unwrap_or_else(|_| {
                panic!(
                    "EnlargedAabb missing for moved collider entity {:?}",
                    entity
                )
            });

            // Update the proxy's AABB.
            update_proxy_fn(tree, proxy_id, Aabb::from(enlarged_aabb.get()));

            // Record the moved proxy.
            let proxy_key = ColliderTreeProxyKey::new(proxy_id, tree_type);
            if moved_proxies.insert(proxy_key) {
                tree.moved_proxies.push(proxy_id);
            }

            // Clear the least significant set bit
            bits &= bits - 1;
        }
    }
}

fn clear_moved_proxies(mut moved_proxies: ResMut<MovedProxies>, mut trees: ResMut<ColliderTrees>) {
    clear_moves(&mut moved_proxies, &mut trees);
}

#[cfg(any(feature = "parry-f32", feature = "parry-f64"))]
fn clear_site_moves(sites: site_admission::routing::Writes) {
    sites.begin(true).each(|t, m, _| clear_moves(m, t));
}

fn clear_moves(moved_proxies: &mut MovedProxies, trees: &mut ColliderTrees) {
    moved_proxies.clear();
    trees.iter_trees_mut().for_each(|t| t.moved_proxies.clear());
}

#[cfg(test)]
#[cfg(feature = "default-collider")]
mod tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;
    use core::time::Duration;

    /// Removing a collider's rigid body (Case 3) moves its proxy to the
    /// standalone tree. The `ColliderTreeProxyKey` on the entity has to follow,
    /// or the entity is left addressing a slot in the old tree that it no
    /// longer owns.
    #[test]
    fn removing_rigid_body_updates_proxy_key() {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            PhysicsPlugins::default(),
            bevy::asset::AssetPlugin::default(),
            #[cfg(feature = "collider-from-mesh")]
            bevy::mesh::MeshPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )));
        app.finish();

        fn proxy_key(app: &App, entity: Entity) -> ColliderTreeProxyKey {
            *app.world().get::<ColliderTreeProxyKey>(entity).unwrap()
        }

        let collider = app
            .world_mut()
            .spawn((
                RigidBody::Static,
                Collider::capsule(0.5, 2.0),
                Transform::default(),
            ))
            .id();
        app.update();

        assert!(proxy_key(&app, collider).is_static());

        app.world_mut().entity_mut(collider).remove::<RigidBody>();
        app.update();

        let key = proxy_key(&app, collider);
        let trees = app.world().resource::<ColliderTrees>();
        assert!(
            key.is_standalone(),
            "proxy key should point to the standalone tree after the body is removed, got {key:?}"
        );
        assert_eq!(
            trees.get_proxy(key).map(|p| p.collider),
            Some(collider),
            "proxy key should resolve to this collider's own proxy"
        );
        assert_eq!(trees.static_tree.proxies.len(), 0);
        assert_eq!(trees.standalone_tree.proxies.len(), 1);
    }
}
