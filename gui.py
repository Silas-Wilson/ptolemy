import threading
from enum import Enum, auto

from imgui_bundle import imgui, hello_imgui

from pipeline import run_pipeline
from sounds import play_sound
from settings import load_last_directory, save_last_directory


class Stage(Enum):
    INPUT = auto()
    EMBEDDING = auto()
    LAYOUT = auto()
    READY = auto()

class AppState:
    def __init__(self):
        self.stage = Stage.READY
        self.path_input = ""
        self.nodes = []
        self.progress = (0, 1)
        self.lock = threading.Lock()

        # Main thread only
        self.pan = imgui.ImVec2(0.0, 0.0)
        self.zoom = 1.0
        self.searching = False
        self.search_text = ""


NODE_RADIUS = 10.0
ZOOM_MIN, ZOOM_MAX = 1.0, 50.0
PAN_SPEED = 25
ZOOM_STEP = 0.5

SEARCH_INPUT_WIDTH = 100
OPEN_SEARCH_INPUT = imgui.Key.mod_ctrl | imgui.Key.f
CLOSE_SEARCH_INPUT = imgui.Key.escape

def worker(state: AppState, root: str):
    def on_progress(done: int, total: int):
        with state.lock:
            state.progress = (done, total)
            if done == total:
                state.stage = Stage.LAYOUT

    nodes = run_pipeline(root, on_progress)

    save_last_directory(root)

    with state.lock:
        state.nodes = nodes
        state.stage = Stage.READY


def draw_input_screen(state: AppState):
    imgui.text("Library path:")
    _, state.path_input = imgui.input_text("##path", state.path_input)
    if imgui.button("Load"):
        state.stage = Stage.EMBEDDING
        threading.Thread(target=worker, args=(state, state.path_input), daemon=True).start()


def draw_loading_screen(state: AppState):
    with state.lock:
        done, total = state.progress
    imgui.text(f"Computing embeddings... ({done}/{total})")
    imgui.progress_bar(done / total, imgui.ImVec2(-1, 0))

def draw_layout_screen():
    imgui.text("Computing 2D layout...")

def draw_import_button(state: AppState):
    avail = imgui.get_content_region_avail()
    button_size = imgui.ImVec2(160, 40)
    imgui.set_cursor_pos(imgui.ImVec2(
        (avail.x - button_size.x) / 2,
        (avail.y - button_size.y) / 2,
    ))
    if imgui.button("Import Shit", button_size):
        state.stage = Stage.INPUT


def draw_graph(state: AppState):
    with state.lock:
        nodes = state.nodes

    if not nodes:
        draw_import_button(state)
        return

    canvas_pos = imgui.get_cursor_screen_pos()
    canvas_size = imgui.get_content_region_avail()
    draw_list = imgui.get_window_draw_list()

    imgui.invisible_button("canvas", canvas_size)
    imgui.set_cursor_screen_pos(canvas_pos)
    is_canvas_hovered = imgui.is_item_hovered()

    io = imgui.get_io()

    if is_canvas_hovered and not io.key_ctrl:
        state.pan.x += io.mouse_wheel_h * PAN_SPEED
        state.pan.y += io.mouse_wheel * PAN_SPEED

    if is_canvas_hovered and io.key_ctrl and io.mouse_wheel != 0:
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

    canvas_min = canvas_pos
    canvas_max = imgui.ImVec2(canvas_pos.x + canvas_size.x, canvas_pos.y + canvas_size.y)
    margin = NODE_RADIUS + 4

    mouse_pos = io.mouse_pos
    clicked = is_canvas_hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left)
    hovered_node = None
    hovered_dist_sq = margin * margin

    search_text_normalized = state.search_text.strip().lower()

    for node in nodes:
        if state.searching and search_text_normalized not in node["name_lower"]:
            continue

        wx, wy = node["pos"]
        screen_pos = imgui.ImVec2(
            canvas_pos.x + state.pan.x + wx * state.zoom,
            canvas_pos.y + state.pan.y + wy * state.zoom,
        )

        if not (canvas_min.x - margin <= screen_pos.x <= canvas_max.x + margin and
                canvas_min.y - margin <= screen_pos.y <= canvas_max.y + margin):
            continue

        draw_list.add_circle_filled(screen_pos, NODE_RADIUS, imgui.IM_COL32(100, 180, 255, 255))

        if is_canvas_hovered:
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
            hovered_node["name"],
        )
        if clicked:
            play_sound(hovered_node["path"])

    draw_list.pop_clip_rect()

def handle_search_input(state: AppState):
    if imgui.is_key_chord_pressed(OPEN_SEARCH_INPUT):
        state.searching = True
        imgui.set_keyboard_focus_here(0)
    elif imgui.is_key_pressed(CLOSE_SEARCH_INPUT):
        state.searching = False

    if state.searching:
        imgui.set_next_item_width(SEARCH_INPUT_WIDTH)
        _, state.search_text = imgui.input_text("##search", state.search_text)

def frame(state: AppState):
    imgui.begin("ptolemy")

    with state.lock:
        stage = state.stage

    if stage == Stage.INPUT:
        draw_input_screen(state)
    elif stage == Stage.EMBEDDING:
        draw_loading_screen(state)
    elif stage == Stage.LAYOUT:
        draw_layout_screen()
    elif stage == Stage.READY:
        draw_graph(state)
        handle_search_input(state)

    imgui.end()


def run():
    state = AppState()

    last_dir = load_last_directory()
    if last_dir:
        state.stage = Stage.EMBEDDING
        threading.Thread(target=worker, args=(state, last_dir), daemon=True).start()

    hello_imgui.run(lambda: frame(state), window_title="ptolemy", window_size=(800, 600))


if __name__ == "__main__":
    run()
    