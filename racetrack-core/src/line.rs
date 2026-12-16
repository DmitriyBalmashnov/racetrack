use crate::state::{Position};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineSegment {
    pub start: Position,
    pub end: Position,
}

impl LineSegment {
    pub fn thin_iter(&self) -> ThinBresenham {
        ThinBresenham::new(self.start, self.end)
    }

    pub fn thick_iter(&self) -> ThickBresenham {
        ThickBresenham::new(self.start, self.end)
    }
}

pub struct ThinBresenham {
    x: i32,
    y: i32,
    dx: i32,
    dy: i32,
    sx: i32,
    sy: i32,
    end_x: i32,
    end_y: i32,
    error: i32,
    is_done: bool,
}

impl ThinBresenham {
    pub fn new(start: Position, end: Position) -> Self {
        let dx = (start.x - end.x).abs();
        let dy = -(start.y - end.y).abs();
        let sx = if start.x < end.x {1} else {-1};
        let sy = if start.y < end.y {1} else {-1};
        let error = dx + dy;

        ThinBresenham {
            x: start.x,
            y: start.y,
            dx,
            dy,
            sx,
            sy,
            error,
            end_x: end.x,
            end_y: end.y,
            is_done: start == end
        }
    }
}

impl Iterator for ThinBresenham {
    type Item = Position;

    fn next(&mut self) -> Option<Position> {
        if self.is_done {
            return None
        }
        let next_position = Some(Position::new(self.x, self.y));
        let e2 = 2*self.error;
        if e2 >= self.dy {
            if self.x==self.end_x { self.is_done = true; }
            self.error += self.dy;
            self.x += self.sx;
        }
        if e2 <= self.dx {
            if self.y==self.end_y {self.is_done = true; }
            self.error += self.dx;
            self.y += self.sy;
        }
        return next_position
    }
}

pub struct ThickBresenham {
    x: i32,
    y: i32,
    dx: i32,
    dy: i32,
    sx: i32,
    sy: i32,
    error: i32,
    steps_remaining: i32,
}

impl ThickBresenham {
    pub fn new(start: Position, end: Position) -> Self {
        let dx = (start.x - end.x).abs();
        let dy = (start.y - end.y).abs();
        let sx = if start.x < end.x {1} else {-1};
        let sy = if start.y < end.y {1} else {-1};
        let error = 0;

        ThickBresenham {
            x: start.x,
            y: start.y,
            dx,
            dy,
            sx,
            sy,
            error,
            steps_remaining: (dx+dy+1),
        }
    }
}

impl Iterator for ThickBresenham {
    type Item = Position;

    fn next(&mut self) -> Option<Position> {
        if self.steps_remaining <= 0 {
            return None
        }

        let next_position = Some(Position::new(self.x, self.y));

        let e1 = self.error + self.dy;
        let e2 = self.error - self.dx;

        if e1.abs() < e2.abs() {
            self.x += self.sx;
            self.error = e1;
        } else {
            self.y += self.sy;
            self.error = e2;
        }

        self.steps_remaining -= 1;
        return next_position
    }
}
