use crate::line::LineSegment;
use glam::IVec2;
use rand::seq::IndexedRandom;
use serde::{Deserialize, Serialize};
use stride_index::DynStrideIndex;
use stride_index::primitives::{DynBoundedI32, DynBoundedI32Spec};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GridCell {
    Empty,
    Wall,
    Start,
    Finish,
}

pub trait ManhattanLength {
    fn manhattan_length(&self) -> i32;
}

impl ManhattanLength for IVec2 {
    fn manhattan_length(&self) -> i32 {
        self.x.abs() + self.y.abs()
    }
}

pub type Position = IVec2;
pub type Velocity = IVec2;

#[derive(Debug, Hash, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CarState {
    pub pos: Position,
    pub vel: Velocity,
}

/// Tabular index key for [`CarState`], deriving [`DynStrideIndex`] directly.
#[derive(Debug, Hash, Clone, Copy, PartialEq, Eq, DynStrideIndex)]
pub struct CarStateKey {
    pub x: DynBoundedI32,
    pub y: DynBoundedI32,
    pub vx: DynBoundedI32,
    pub vy: DynBoundedI32,
}

impl CarStateKeySpec {
    pub const fn new(width: usize, height: usize, max_vel: i32) -> Self {
        Self {
            x: DynBoundedI32Spec::new(0, width as i32 - 1),
            y: DynBoundedI32Spec::new(0, height as i32 - 1),
            vx: DynBoundedI32Spec::new(-max_vel, max_vel),
            vy: DynBoundedI32Spec::new(-max_vel, max_vel),
        }
    }
}

impl From<CarState> for CarStateKey {
    #[inline(always)]
    fn from(s: CarState) -> Self {
        Self {
            x: s.pos.x.into(),
            y: s.pos.y.into(),
            vx: s.vel.x.into(),
            vy: s.vel.y.into(),
        }
    }
}

impl From<CarStateKey> for CarState {
    #[inline(always)]
    fn from(k: CarStateKey) -> Self {
        Self {
            pos: Position::new(k.x.get(), k.y.get()),
            vel: Velocity::new(k.vx.get(), k.vy.get()),
        }
    }
}

pub struct RaceCarGrid {
    pub grid: Box<[GridCell]>,
    start_positions: Box<[Position]>,
    pub width: usize,
    pub height: usize,
}

impl RaceCarGrid {
    pub fn get(&self, pos: Position) -> GridCell {
        if pos.x < 0 
           || pos.x >= self.width as i32 
           || pos.y < 0 
           || pos.y >= self.height as i32
             {
            return GridCell::Wall;
        }
        let index = pos.x + pos.y * (self.width as i32);
        self.grid[index as usize]
    }

    pub fn random_start_pos(&self) -> Option<Position> {
        self.start_positions.choose(&mut rand::rng()).copied()
    }
}

pub struct MapBuilder {
    grid: Box<[GridCell]>,
    width: usize,
    height: usize,
}

impl MapBuilder {
    pub fn new(width: usize, height: usize) -> Self {
        MapBuilder {
            grid: vec![GridCell::Empty; height * width].into_boxed_slice(),
            width,
            height,
        }
    }

    pub fn bake(self) -> RaceCarGrid {
        let mut start_positions: Vec<Position> = vec![];
        
        start_positions.extend(
            self.grid
                .iter()
                .enumerate()
                .filter(|&(_, item)| *item == GridCell::Start)
                .map(|(i, _)| Position::new((i % self.width) as i32, (i / self.width) as i32))
        );

        RaceCarGrid {
            grid: self.grid,
            start_positions: start_positions.into_boxed_slice(),
            width: self.width,
            height: self.height,
        }
    }

    pub fn setline(self, start: Position, end: Position, item: GridCell) -> Self {
        self.draw(LineSegment { start, end }.thick_iter(), item)
    }

    fn set_mut(&mut self, pos: Position, item: GridCell) {
        if pos.x >= 0 && pos.x < self.width as i32 && pos.y >= 0 && pos.y < self.height as i32 {
            let index = pos.y as usize * self.width + pos.x as usize;
            self.grid[index] = item;
        }
    }

    pub fn set(mut self, pos: Position, item: GridCell) -> Self {
        self.set_mut(pos, item);
        self
    }

    pub fn draw<I>(mut self, iter: I, item: GridCell) -> Self
    where
        I: IntoIterator<Item = Position>,
    {
        for coord in iter {
            self = self.set(coord, item);
        }
        self
    }
}
