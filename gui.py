import threading
from enum import Enum, auto

import numpy as np
from imgui_bundle import imgui, hello_imgui
from pathlib import Path

from file_reader import get_paths
from embeddings import get_or_compute_embedding, get_coordinates, unload_model
from sounds import play_sound


class Stage(Enum):
    INPUT = auto()
    LOADING = auto()
    READY = auto()


class AppState:
    def __init__(self):
        self.stage = Stage.INPUT
        self.path_input = ""
        self.nodes = []
        self.progress = (0, 1)
        self.lock = threading.Lock()

        # canvas view state
        self.pan = imgui.ImVec2(0.0, 0.0)
        self.zoom = 1.0


NODE_RADIUS = 10.0
ZOOM_MIN, ZOOM_MAX = 1.0, 50.0
PAN_SPEED = 25
ZOOM_STEP = 0.5


def worker(state: AppState, root: str):
    paths = get_paths(root, "wav")
    total = len(paths)

    embeddings, valid_paths = [], []
    for i, path in enumerate(paths):
        emb = get_or_compute_embedding(path)
        if emb is not None:
            embeddings.append(emb)
            valid_paths.append(path)
        with state.lock:
            state.progress = (i + 1, total)

    unload_model()
    coords = get_coordinates(np.array(embeddings))
    nodes = [{"path": p, "pos": tuple(c)} for p, c in zip(valid_paths, coords)]

    with state.lock:
        state.nodes = nodes
        state.stage = Stage.READY


def draw_input_screen(state: AppState):
    imgui.text("Library path:")
    _, state.path_input = imgui.input_text("##path", state.path_input)
    if imgui.button("Load"):
        state.stage = Stage.LOADING
        threading.Thread(target=worker, args=(state, state.path_input), daemon=True).start()


def draw_loading_screen(state: AppState):
    with state.lock:
        done, total = state.progress
    imgui.text(f"Computing embeddings... ({done}/{total})")
    imgui.progress_bar(done / total, imgui.ImVec2(-1, 0))


def draw_graph(state: AppState):
    canvas_pos = imgui.get_cursor_screen_pos()
    canvas_size = imgui.get_content_region_avail()
    draw_list = imgui.get_window_draw_list()

    imgui.invisible_button("canvas", canvas_size)
    is_hovered = imgui.is_item_hovered()

    io = imgui.get_io()

    if is_hovered and not io.key_ctrl:
        state.pan.x += io.mouse_wheel_h * PAN_SPEED
        state.pan.y += io.mouse_wheel * PAN_SPEED

    if is_hovered and io.key_ctrl and io.mouse_wheel != 0:
        old_zoom = state.zoom
        state.zoom = max(ZOOM_MIN, min(ZOOM_MAX, state.zoom + io.mouse_wheel * ZOOM_STEP))
        mx = io.mouse_pos.x - canvas_pos.x - state.pan.x
        my = io.mouse_pos.y - canvas_pos.y - state.pan.y
        state.pan.x -= mx * (state.zoom / old_zoom - 1)
        state.pan.y -= my * (state.zoom / old_zoom - 1)

    draw_list.push_clip_rect(
        canvas_pos,
        imgui.ImVec2(canvas_pos.x + canvas_size.x, canvas_pos.y + canvas_size.y),
        True,
    )

    with state.lock:
        nodes = state.nodes

    canvas_min = canvas_pos
    canvas_max = imgui.ImVec2(canvas_pos.x + canvas_size.x, canvas_pos.y + canvas_size.y)
    margin = NODE_RADIUS + 4

    mouse_pos = io.mouse_pos
    clicked = is_hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left)
    hovered_node = None
    hovered_dist_sq = margin * margin

    for node in nodes:
        wx, wy = node["pos"]
        screen_pos = imgui.ImVec2(
            canvas_pos.x + state.pan.x + wx * state.zoom,
            canvas_pos.y + state.pan.y + wy * state.zoom,
        )

        if not (canvas_min.x - margin <= screen_pos.x <= canvas_max.x + margin and
                canvas_min.y - margin <= screen_pos.y <= canvas_max.y + margin):
            continue  # off-screen — no draw call, no hit test, nothing further

        draw_list.add_circle_filled(screen_pos, NODE_RADIUS, imgui.IM_COL32(100, 180, 255, 255))

        if is_hovered:
            dx = mouse_pos.x - screen_pos.x
            dy = mouse_pos.y - screen_pos.y
            dist_sq = dx * dx + dy * dy
            if dist_sq <= hovered_dist_sq:
                hovered_node = node
                hovered_dist_sq = dist_sq
                hovered_screen_pos = screen_pos

    if hovered_node is not None:
        draw_list.add_text(
            imgui.ImVec2(hovered_screen_pos.x + NODE_RADIUS + 4, hovered_screen_pos.y - 7),
            imgui.IM_COL32(255, 255, 255, 255),
            Path(hovered_node["path"]).name,
        )
        if clicked:
            play_sound(hovered_node["path"])

    draw_list.pop_clip_rect()


def frame(state: AppState):
    imgui.begin("ptolemy")

    with state.lock:
        stage = state.stage

    if stage == Stage.INPUT:
        draw_input_screen(state)
    elif stage == Stage.LOADING:
        draw_loading_screen(state)
    elif stage == Stage.READY:
        draw_graph(state)

    imgui.end()


def run():
    state = AppState()
    hello_imgui.run(lambda: frame(state), window_title="ptolemy", window_size=(800, 600))


if __name__ == "__main__":
    run()