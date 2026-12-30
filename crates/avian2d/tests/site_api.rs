#![cfg(all(
    feature = "2d",
    feature = "default-collider",
    feature = "parallel",
    feature = "xpbd_joints",
    not(target_arch = "wasm32"),
    not(target_os = "unknown")
))]
use avian2d as avian;
#[path = "../../../tests/site_api.rs"]
mod cases;

use avian::prelude::Collider;
use bevy::math::{Dir2 as Dir, Rot2 as Rot, Vec2 as Vector};
use bevy_shape::Ray2d as Ray;

fn ball() -> Collider {
    Collider::circle(0.125)
}
fn slab(height: f32) -> Collider {
    Collider::rectangle(0.125, height * 2.)
}
