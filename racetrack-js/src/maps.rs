use racetrack_core::{GridCell, MapBuilder, Position, RaceCarGrid};

pub fn build_map(name: &str) -> RaceCarGrid {
    match name {
        "small" => build_map_small(),
        "medium" => build_map_medium(),
        "hard" => build_map_hard(),
        _ => build_map_large(),
    }
}

fn build_map_small() -> RaceCarGrid {
    MapBuilder::new(9, 9)
        .setline(Position::new(0, 0), Position::new(8, 0), GridCell::Wall)
        .setline(Position::new(0, 0), Position::new(0, 8), GridCell::Wall)
        .setline(Position::new(8, 0), Position::new(8, 8), GridCell::Wall)
        .setline(Position::new(0, 8), Position::new(8, 8), GridCell::Wall)
        .setline(Position::new(1, 0), Position::new(3, 0), GridCell::Start)
        .setline(Position::new(8, 5), Position::new(8, 7), GridCell::Finish)
        .bake()
}

fn build_map_medium() -> RaceCarGrid {
    MapBuilder::new(21, 21)
        .setline(Position::new(0, 0), Position::new(20, 0), GridCell::Wall)
        .setline(Position::new(0, 0), Position::new(0, 20), GridCell::Wall)
        .setline(Position::new(20, 0), Position::new(20, 20), GridCell::Wall)
        .setline(Position::new(0, 20), Position::new(20, 20), GridCell::Wall)
        .setline(Position::new(0, 10), Position::new(20, 16), GridCell::Wall)
        .setline(Position::new(6, 0), Position::new(6, 5), GridCell::Wall)
        .setline(Position::new(6, 5), Position::new(20, 9), GridCell::Wall)
        .setline(Position::new(1, 0), Position::new(5, 0), GridCell::Start)
        .setline(Position::new(20, 10), Position::new(20, 15), GridCell::Finish)
        .bake()
}

fn build_map_large() -> RaceCarGrid {
    MapBuilder::new(41, 41)
        .setline(Position::new(0, 0), Position::new(40, 0), GridCell::Wall)
        .setline(Position::new(0, 0), Position::new(0, 40), GridCell::Wall)
        .setline(Position::new(40, 0), Position::new(40, 40), GridCell::Wall)
        .setline(Position::new(0, 40), Position::new(40, 40), GridCell::Wall)
        .setline(Position::new(0, 20), Position::new(40, 32), GridCell::Wall)
        .setline(Position::new(12, 0), Position::new(12, 10), GridCell::Wall)
        .setline(Position::new(12, 10), Position::new(40, 18), GridCell::Wall)
        .setline(Position::new(1, 0), Position::new(11, 0), GridCell::Start)
        .setline(Position::new(40, 19), Position::new(40, 31), GridCell::Finish)
        .bake()
}

fn build_map_hard() -> RaceCarGrid {
    MapBuilder::new(41, 41)
        .setline(Position::new(0, 0), Position::new(40, 0), GridCell::Wall)
        .setline(Position::new(0, 0), Position::new(0, 40), GridCell::Wall)
        .setline(Position::new(40, 0), Position::new(40, 40), GridCell::Wall)
        .setline(Position::new(0, 40), Position::new(40, 40), GridCell::Wall)
        .setline(Position::new(1, 0), Position::new(4, 0), GridCell::Start)
        .setline(Position::new(40, 35), Position::new(40, 39), GridCell::Finish)
        .setline(Position::new(5, 0), Position::new(5, 5), GridCell::Wall)
        .setline(Position::new(5, 5), Position::new(10, 5), GridCell::Wall)
        .setline(Position::new(0, 8), Position::new(7, 8), GridCell::Wall)
        .setline(Position::new(7, 8), Position::new(7, 13), GridCell::Wall)
        .setline(Position::new(10, 5), Position::new(10, 10), GridCell::Wall)
        .setline(Position::new(10, 10), Position::new(15, 10), GridCell::Wall)
        .setline(Position::new(7, 13), Position::new(12, 13), GridCell::Wall)
        .setline(Position::new(12, 13), Position::new(12, 18), GridCell::Wall)
        .setline(Position::new(15, 10), Position::new(15, 15), GridCell::Wall)
        .setline(Position::new(15, 15), Position::new(20, 15), GridCell::Wall)
        .setline(Position::new(12, 18), Position::new(17, 18), GridCell::Wall)
        .setline(Position::new(17, 18), Position::new(17, 23), GridCell::Wall)
        .setline(Position::new(20, 15), Position::new(40, 34), GridCell::Wall)
        .setline(Position::new(17, 23), Position::new(40, 40), GridCell::Wall)
        .bake()
}
