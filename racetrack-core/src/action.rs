use glam::IVec2;
use serde::{Deserialize, Serialize};
use stride_index::StrideIndex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, StrideIndex)]
#[repr(i8)]
pub enum Accel {
    DEC = -1,
    NONE = 0,
    ACC = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, StrideIndex)]
pub struct Action {
    pub x: Accel,
    pub y: Accel,
}

impl Action {
    pub fn to_accel(&self) -> IVec2 {
        IVec2 {
            x: self.x as i32,
            y: self.y as i32,
        }
    }
}
