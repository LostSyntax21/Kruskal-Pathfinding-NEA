"""
Weighted-Randomised Kruskal maze generator + visual path-finding demo
------------------------------------------------------------------
Author:  NicknamedTwice
"""

# ───────── standard library ─────────
from __future__ import annotations            # allows forward type refs like list["Class"]
import heapq                                  # priority queue for dijkstra and a*
import math                                   # maths utilities eg ceil hypot
import random                                 # random numbers and shuffling
import sys                                    # system level info like maxsize and argv
import webbrowser                             # open github link from settings

# collections and typing give nicer containers and type hints
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

# ───────── third-party library ─────────
import pygame                                 # main gui and drawing library

# ──────────────────────────────────────────────────────────────────
#  CONSTANTS
# ──────────────────────────────────────────────────────────────────
PANEL_WIDTH, MAZE_W, MAZE_H = 200, 1_000, 700     # gui panel and canvas sizes in px
TOTAL_W, TOTAL_H = PANEL_WIDTH + MAZE_W, MAZE_H   # full window size

WALL_PX      = 3        # visual thickness of 1 maze wall
DEFAULT_CELLS = 30      # default maze is 30x30 cells
SPEED_CONTROL = 15      # lower number means faster animation
DELAY_FACTOR  = 0.5     # master multiplier for ui["next"] timing

# kruskal weight buckets control wall removal probability
W_LOW, W_LM, W_MED, W_MH, W_HI, W_MAX = 1, 2, 5, 10, 15, 17
_BASE_WEIGHTS = [
    W_MAX, W_HI, W_MED, W_HI, W_MH, W_LM, W_MED, W_LM, W_LOW
]
WEIGHTS = [2 ** (w * 0.5) for w in _BASE_WEIGHTS]   # exponential scaling to bias choices

# rgb colour tuples grouped for easy tweak
WHITE        = (255, 255, 255)
BLACK        = (0, 0, 0)
GREY         = (50, 50, 50)
LIGHT_GREY   = (200, 200, 200)
DARK_GREY    = (35, 35, 35)
ACCENT_BLUE  = (0, 140, 255)
PATH_COLOUR  = (46, 204, 0)
SOLVE_COL = [                                          # gradient for end-game path
    (255, 255, 208), (255, 255, 176), (255, 255, 144),
    (255, 255, 112), (255, 255,  80), (255, 255,  48),
    (255, 255,  16),
]
MODAL_BG            = (30, 30, 30)
MODAL_HEADER_BG     = (45, 45, 45)
MODAL_OVERLAY_ALPHA = 200

FRONTIER_COLOUR = (255, 255, 0)   # search frontier tint
PATH_COLOUR     = (46, 204, 0)    # final solution tint

# ──────────────────────────────────────────────────────────────────
#  GLOBAL STATE
#  these top-level variables are mutated during runtime and reset()
# ──────────────────────────────────────────────────────────────────
maze: Dict[str, Any] = {}      # structural data of current maze
solve: Dict[str, Any] = {}     # current solving algorithm state
ui:    Dict[str, Any] = {}     # menu and timing state

UF: List[int] = []             # union-find forest for kruskal generator
WALL_Q: List[List] = []        # 9 buckets, one per wall type
WALLS_BY_IDX: List[Optional[dict]] = []   # flat lookup list for walls

CELL_SIZE = 0      # px per cell calculated in reset()
OFFSET_X  = 0      # top-left drawing offset so maze is centred
OFFSET_Y  = 0

draw_surf: pygame.Surface                   # off-screen drawing canvas
screen_ref: Optional[pygame.Surface] = None # main window reference

seed_pending: Optional[int] = None          # seed entered by user but not applied yet
last_seed:  Optional[int] = None            # last seed actually used
seed_control = {"fixed_seed": None}         # if not None generator always reuses it

PRESETS: List[dict] = []        # saved colour + size presets for current session
pending_preset: Optional[dict] = None  # hold preset chosen for application after modal closes

# ──────────────────────────────────────────────────────────────────
#  SMALL HELPERS
#  quick utility functions that keep main code tidy
# ──────────────────────────────────────────────────────────────────
rand = random.randrange  # local alias to shorten calls

def push_rand(container: list, item: Any) -> None:
    """insert item at a random position in container"""
    container.insert(rand(len(container) + 1), item)

# ──────────────────────────────────────────────────────────────────
#  GUI WIDGETS
#  slider button modal etc are hand-rolled so pygame beginners
#  can see how ui elements work without external toolkit
# ──────────────────────────────────────────────────────────────────
class Slider:
    """horizontal slider to pick integer values like maze size"""
    def __init__(  # initialise slider geometry and state
        self, x: int, y: int, w: int,  # accept position and width parameters
        vmin: int, vmax: int, initial: int, label: str  # accept value range, initial value, and display label
    ) -> None:  # conclude initialiser signature
        self.rect = pygame.Rect(x, y, w, 4)  # create a thin rectangle representing the slider track
        self.vmin = vmin  # store the minimum selectable value
        self.vmax = vmax  # store the maximum selectable value
        self.val = initial  # store the current slider value
        self.label = label  # store the slider label text
        self.knob_r = 10  # set the radius of the slider knob
        self.font = pygame.font.SysFont(None, 24)  # prepare font for rendering labels and values
        self.drag = False  # track whether the knob is currently being dragged
        self.locked = False  # track whether the slider is disabled

    def get(self) -> int:  # provide accessor to retrieve current value
        return self.val  # return the stored slider value

    def set_locked(self, lock: bool) -> None:  # allow external code to enable or disable the slider
        self.locked = lock  # update the locked flag accordingly

    def _knob_hit(self, pos: Tuple[int, int]) -> bool:  # determine whether a given position overlaps the knob area
        return self.rect.inflate(20, 20).collidepoint(pos)  # use an inflated rectangle for easier dragging

    def _update(self, mx: int) -> None:  # update slider value based on mouse x-coordinate
        r = max(0.0, min(1.0, (mx - self.rect.x) / self.rect.w))  # normalise x position to [0,1] range over the track
        self.val = int(self.vmin + r * (self.vmax - self.vmin))  # interpolate between min and max to set current value

    def handle(self, ev: pygame.event.Event) -> None:  # process input events affecting the slider
        if self.locked:  # skip handling if slider is locked
            return  # exit early when interaction is disabled

        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:  # react to left mouse button presses
            if self._knob_hit(ev.pos):  # check if the press occurred on the knob
                self.drag = True  # mark knob as being dragged
                self._update(ev.pos[0])  # immediately update value to match mouse position

        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:  # react to left mouse button release
            self.drag = False  # stop dragging when mouse button is released

        elif ev.type == pygame.MOUSEMOTION and self.drag:  # react to mouse movement during dragging
            self._update(ev.pos[0])  # update slider value using current mouse horizontal position

    def draw(self, surf: pygame.Surface) -> None:  # render the slider onto the provided surface
        pygame.draw.rect(  # draw the slider track as a rectangle
            surf,  # specify the surface to draw on
            DARK_GREY if self.locked else LIGHT_GREY,  # use darker colour when disabled, lighter when active
            self.rect,  # use the stored rectangle for track geometry
        )
        kx = self.rect.x + int(  # compute x-coordinate for the knob center relative to slider value
            (self.val - self.vmin) / (self.vmax - self.vmin) * self.rect.w
        )
        pygame.draw.circle(surf, WHITE, (kx, self.rect.y + 2), self.knob_r)  # draw the knob as a white circle
        label_surf = self.font.render(f"{self.label}: {self.val}", True, WHITE)  # render label with current value
        surf.blit(label_surf, (self.rect.x, self.rect.y - 25))  # position label above the slider track

class Button:
    """simple rectangle button with text"""
    def __init__(self, x: int, y: int, w: int, h: int, text: str) -> None:  # initialise button with geometry and label
        self.rel_rect = pygame.Rect(x, y, w, h)  # store the button rectangle relative to its parent container
        self.abs_rect = self.rel_rect.copy()  # prepare a mutable absolute rectangle for rendering calculations
        self.text = text  # store button text
        self.font = pygame.font.SysFont(None, 24)  # initialise font for button label rendering
        self.active = False  # track whether the button is in an active (toggled) state

    def draw(self, surf: pygame.Surface) -> None:  # draw the button onto the given surface
        base_col = (  # determine base colour based on hover state
            LIGHT_GREY if not self.abs_rect.collidepoint(pygame.mouse.get_pos())
            else (220, 220, 220)
        )
        colour = ACCENT_BLUE if self.active else base_col  # use accent colour when active, otherwise base colour
        pygame.draw.rect(surf, colour, self.abs_rect, border_radius=6)  # draw the button rectangle with rounded corners
        text_surf = self.font.render(self.text, True, BLACK)  # render button label text in black
        surf.blit(text_surf, text_surf.get_rect(center=self.abs_rect.center))  # center label within the button

    def handle(self, ev: pygame.event.Event) -> bool:  # handle mouse click events
        return (  # return True when the button detects a left-click inside its bounds
            ev.type == pygame.MOUSEBUTTONDOWN
            and ev.button == 1
            and self.abs_rect.collidepoint(ev.pos)
        )

class _Section:
    """
    internal helper class used by Modal
    represents one item in the collapsible settings tree
    """
    def __init__(  # initialise section with label and optional child sections
        self,
        label: str,  # receive display label for the section
        bw: int, bh: int, gap: int,  # receive button width, height, and vertical gap
        children: Optional[List["_Section"]] = None,  # optionally receive nested subsections
    ) -> None:  # conclude initialiser signature
        self.label_base = label  # store the original label string
        self.children = children or []  # store children, defaulting to empty list
        self.is_dropdown = bool(self.children)  # determine whether the section can expand
        self.expanded = False  # track whether the section is expanded
        self.anim = 0.0  # initialise easing value for smooth expansion animation
        self.bw, self.bh, self.gap = bw, bh, gap  # store geometry parameters
        self.button = Button(0, 0, bw, bh, self._txt())  # create a button representing this section

    def _txt(self) -> str:  # generate label text including arrow indicators for dropdowns
        if not self.is_dropdown:  # skip arrow symbols for leaf sections
            return self.label_base  # return plain label text
        return f"{self.label_base}  {'^' if self.expanded else 'v'}"  # include arrow showing expansion state

    def toggle(self) -> None:  # toggle the expanded/collapsed state
        if self.is_dropdown:  # only act if the section has children
            self.expanded = not self.expanded  # flip the expanded flag
            self.button.text = self._txt()  # update button label to reflect new state

    def full_children_height(self) -> int:  # compute total height occupied by children when fully expanded
        return 0 if not self.is_dropdown else len(self.children) * (self.bh + self.gap)  # return combined height or zero

class Modal:
    """
    pop-up window that hosts settings actions and live preview
    """
    def __init__(self) -> None:  # initialise modal geometry, widgets, and state
        self.full_w = int(MAZE_W * 0.9)  # set modal width to 90% of maze area width
        self.h = int(MAZE_H * 0.7)  # set modal height to 70% of maze area height
        self.left_w = self.full_w // 2  # allocate half the width to the button panel
        self.right_w = self.full_w - self.left_w  # assign remaining width to preview panel

        self.rect = pygame.Rect(  # create rectangle describing modal position and size
            (TOTAL_W - self.full_w) // 2,
            (TOTAL_H - self.h) // 2,
            self.full_w,
            self.h,
        )

        self.header_h = 50  # set height of modal header bar
        self.font = pygame.font.SysFont(None, 30, bold=True)  # create font for header text
        self.close_rect = pygame.Rect(  # define rectangle for close button area
            self.rect.right - self.header_h,
            self.rect.y,
            self.header_h,
            self.header_h,
        )

        self.bw = int(self.left_w * 0.9)  # calculate width for section buttons
        self.bh = 45  # set height for section buttons
        self.gap = 14  # set vertical gap between section buttons

        self.sections: List[_Section] = [  # build tree of collapsible sections
            _Section(
                "Seed", self.bw, self.bh, self.gap,
                [
                    _Section("set Seed", self.bw, self.bh, self.gap),
                    _Section("Export Seed", self.bw, self.bh, self.gap),
                    _Section("Reset Seed", self.bw, self.bh, self.gap),
                ],
            ),
            _Section(
                "Customise Colours", self.bw, self.bh, self.gap,
                [
                    _Section("Maze solution", self.bw, self.bh, self.gap),
                    _Section("Frontier search", self.bw, self.bh, self.gap),
                ],
            ),
            _Section(
                "Custom Presets", self.bw, self.bh, self.gap,
                [
                    _Section("save preset", self.bw, self.bh, self.gap),
                    _Section("Load preset", self.bw, self.bh, self.gap),
                ],
            ),
            _Section("Open-Source Code", self.bw, self.bh, self.gap),
        ]

        self.palette = self._generate_palette()  # generate colour palette for pickers
        self.palette_cols = 8  # set number of columns for palette grid
        self.selected_colours = {  # track currently selected colours for preview
            "Maze solution": SOLVE_COL[0],
            "Frontier search": SOLVE_COL[1],
        }

        self.scroll = 0  # initialise scroll offset for section list
        self.max_scroll = 0  # initialise maximum scroll value for the list
        self._recalc_layout()  # compute initial layout and scroll metrics

        self.selected_action: Optional[str] = None  # track which action is currently selected
        self.input_text = ""  # buffer text input from user
        self.input_active = False  # track whether text input is focused
        self.reset_time = 0  # track timestamp for reset confirmation message

    # ────────────────────────────────────────────────────────────
    # helpers that build palette list once and layout tree each frame
    # ────────────────────────────────────────────────────────────
    @staticmethod
    def _generate_palette() -> List[Tuple[int, int, int]]:
        """return list of 32 material-like colours split into bright dark pastel grey"""
        def hex_(h: int) -> Tuple[int, int, int]:  # convert hexadecimal colour to RGB tuple
            return (h >> 16 & 255, h >> 8 & 255, h & 255)  # extract red, green, and blue components

        bright = [0xF44336, 0xFF5722, 0xFFC107, 0x4CAF50, 0x009688, 0x03A9F4, 0x3F51B5, 0x9C27B0]  # define bright palette colours
        dark = [0xB71C1C, 0xBF360C, 0xFF8F00, 0x2E7D32, 0x004D40, 0x0277BD, 0x283593, 0x6A1B9A]  # define dark palette colours
        pastel = [0xFFCDD2, 0xFFE0B2, 0xFFF9C4, 0xC8E6C9, 0xB2DFDB, 0xB3E5FC, 0xC5CAE9, 0xE1BEE7]  # define pastel palette colours
        greys = [0xFFFFFF, 0xE0E0E0, 0xBDBDBD, 0x9E9E9E, 0x757575, 0x424242, 0x212121, 0x000000]  # define grayscale palette colours
        palette_hex = bright + dark + pastel + greys  # combine all palette groups into one list
        return [hex_(h) for h in palette_hex]  # convert each hex value into an RGB tuple

    def _recalc_layout(self) -> None:
        """flatten tree into self._flat and compute self.max_scroll with easing"""
        self._flat: list[_Section] = []  # prepare list to store sections in render order
        y = 20  # initialise y-coordinate cursor for placement
        bh_gap = self.bh + self.gap  # precompute combined button height and gap
        EASE = 0.23  # define easing factor for smooth expansion animation

        def recurse(sec: _Section, depth: int) -> None:  # recursively position sections and children
            nonlocal y  # allow modification of outer y variable
            indent = depth * 20  # calculate indentation based on hierarchy depth
            sec.button.rel_rect.topleft = (20 + indent, y)  # position button based on depth and current y
            self._flat.append(sec)  # append section to flattened list for drawing
            y += bh_gap  # advance y-position for next item

            target_h = sec.full_children_height() if sec.expanded else 0  # determine target height for children
            sec.anim += (target_h - sec.anim) * EASE  # smoothly animate towards target height

            used = 0  # track actual height consumed by visible children
            for i, child in enumerate(sec.children):  # iterate through child sections
                needed = (i + 1) * bh_gap  # compute height needed to fully show child list up to index i
                if sec.anim + 1 >= needed:  # check whether animation expansion covers this child
                    recurse(child, depth + 1)  # recurse into child with increased depth
                used = min(sec.anim, len(sec.children) * bh_gap)  # clamp used height to total child area

            y += int(max(0, sec.anim - used))  # add extra spacing for partially expanded sections

        for root in self.sections:  # iterate through top-level sections
            recurse(root, 0)  # position each root section starting at depth zero

        self.content_h = y  # store total height of content area
        self.max_scroll = max(0, self.content_h - (self.h - self.header_h - 20))  # compute maximum scroll based on content overflow

    # ────────────────────────────────────────────────────────────
    # drawing routine splits into backdrop left tree and right preview
    # ────────────────────────────────────────────────────────────
    def draw(self, surf: pygame.Surface) -> None:
        overlay = pygame.Surface((TOTAL_W, TOTAL_H), pygame.SRCALPHA)  # create semi-transparent overlay for background dimming
        overlay.fill((0, 0, 0, MODAL_OVERLAY_ALPHA))  # fill overlay with semi-transparent black
        surf.blit(overlay, (0, 0))  # draw overlay onto the main surface

        pygame.draw.rect(surf, MODAL_BG, self.rect, border_radius=12)  # draw main modal background with rounded corners
        hdr = pygame.Rect(self.rect.x, self.rect.y, self.full_w, self.header_h)  # define header rectangle
        pygame.draw.rect(  # draw modal header bar
            surf, MODAL_HEADER_BG, hdr,
            border_top_left_radius=12, border_top_right_radius=12
        )
        surf.blit(self.font.render("settings", True, WHITE), (hdr.x + 20, hdr.y + 10))  # render and position modal title
        close_font = pygame.font.SysFont(None, 32, bold=True)  # create font for close button label
        surf.blit(  # draw the close button "X" centered within its rectangle
            close_font.render("X", True, WHITE),
            close_font.render("X", True, WHITE).get_rect(center=self.close_rect.center),
        )

        self._recalc_layout()  # ensure layout reflects any animation changes before drawing

        clip = pygame.Rect(self.rect.x, self.rect.y + self.header_h, self.left_w, self.h - self.header_h)  # define clipping area for button list
        prev_clip = surf.get_clip()  # store previous clipping rectangle to restore later
        surf.set_clip(clip)  # restrict drawing to button list area
        for sec in self._flat:  # draw each section button
            sec.button.abs_rect.topleft = (
                self.rect.x + sec.button.rel_rect.x,
                self.rect.y + self.header_h + sec.button.rel_rect.y - self.scroll,
            )
            sec.button.draw(surf)  # render the section button
        surf.set_clip(prev_clip)  # restore original clipping rectangle

        px, py = self.rect.x + self.left_w, self.rect.y + self.header_h  # calculate top-left of preview area
        pw, ph = self.right_w, self.h - self.header_h  # determine preview area dimensions
        preview_rect = pygame.Rect(px, py, pw, ph)  # create preview rectangle
        pygame.draw.rect(surf, DARK_GREY, preview_rect, border_radius=8)  # draw preview background
        inner = preview_rect.inflate(-20, -20)  # create inner rectangle with padding
        pygame.draw.rect(surf, LIGHT_GREY, inner, border_radius=6)  # draw inner preview panel

        if not self.selected_action:  # skip detailed rendering when no action is selected
            return  # exit drawing after base modal when nothing is selected

        font_title = pygame.font.SysFont(None, 28, bold=True)  # create font for action title
        font_txt = pygame.font.SysFont(None, 22)  # create font for action details
        now = pygame.time.get_ticks()  # capture current time for transient messages

        head = font_title.render(self.selected_action, True, BLACK)  # render current action title
        surf.blit(head, (inner.centerx - head.get_width() // 2, inner.y + 10))  # center action title within preview area
        
        # branch per action ------------------------------------------------
        if self.selected_action in ("Maze solution", "Frontier search"):  # handle colour picker views
            cols = self.palette_cols  # use configured number of palette columns
            rows = math.ceil(len(self.palette) / cols)  # determine how many rows are needed
            cell = min((inner.w - 10) // cols, (inner.h - 50) // rows)  # calculate maximum square size for palette cells
            for idx, col in enumerate(self.palette):  # iterate through palette colours
                cx, cy = idx % cols, idx // cols  # determine column and row position for colour
                rect = pygame.Rect(inner.x + 5 + cx * cell, inner.y + 40 + cy * cell, cell - 4, cell - 4)  # compute rectangle for colour swatch
                pygame.draw.rect(surf, col, rect)  # draw the colour swatch
                if col == self.selected_colours[self.selected_action]:  # highlight selected colour
                    pygame.draw.rect(surf, WHITE, rect, 3)  # draw white border around selected swatch
            return  # finish drawing for colour picker

        if self.selected_action == "set Seed":  # handle seed input view
            box_w, box_h = inner.w - 40, 40  # compute text box dimensions
            box = pygame.Rect(inner.centerx - box_w // 2, inner.y + 50, box_w, box_h)  # position text input box
            self._seed_box_rect = box  # store rectangle for event handling reference
            pygame.draw.rect(surf, WHITE, box, border_radius=6)  # draw text input background
            pygame.draw.rect(surf, ACCENT_BLUE if self.input_active else GREY, box, 2, border_radius=6)  # draw border indicating focus state
            txt = self.input_text or "Enter seed..."  # determine displayed text (input or placeholder)
            surf.blit(font_txt.render(txt, True, BLACK), (box.x + 10, box.y + 10))  # render input text inside box
            return  # finish drawing set-seed view

        if self.selected_action == "Reset Seed":  # handle reset seed view
            btn_w, btn_h = 160, 40  # define reset button size
            btn = pygame.Rect(inner.centerx - btn_w // 2, inner.y + 50, btn_w, btn_h)  # position reset button
            pygame.draw.rect(surf, ACCENT_BLUE, btn, border_radius=6)  # draw reset button background
            surf.blit(font_txt.render("Reset Seed", True, WHITE), font_txt.render("Reset Seed", True, WHITE).get_rect(center=btn.center))  # draw button label
            if now - self.reset_time < 2000:  # check if confirmation message should be shown
                conf = font_txt.render("Seed reset!", True, PATH_COLOUR)  # render confirmation message text
                surf.blit(conf, conf.get_rect(centerx=inner.centerx, centery=btn.bottom + 20))  # position confirmation beneath button
            return  # finish drawing reset seed view

        if self.selected_action == "Export Seed":  # handle seed export view
            val = str(last_seed if last_seed is not None else "N/A")  # convert last seed to display string
            txt = font_txt.render(f"Current Seed: {val}", True, ACCENT_BLUE)  # render seed information text
            surf.blit(txt, txt.get_rect(centerx=inner.centerx, centery=inner.y + 70))  # center text in preview area
            return  # finish drawing export seed view

        if self.selected_action == "save preset":  # handle preset saving view
            box_w, box_h = inner.w - 40, 40  # define width and height for preset name input
            box = pygame.Rect(inner.centerx - box_w // 2, inner.y + 60, box_w, box_h)  # position input box
            pygame.draw.rect(surf, WHITE, box, border_radius=6)  # draw input box background
            pygame.draw.rect(surf, ACCENT_BLUE if self.input_active else GREY, box, 2, border_radius=6)  # highlight border when active
            surf.blit(font_txt.render(self.input_text or "Preset name...", True, BLACK), (box.x + 10, box.y + 10))  # render input text or placeholder

            btn_w, btn_h = 120, 40  # define dimensions for save button
            save_btn = pygame.Rect(inner.centerx - btn_w // 2, box.bottom + 20, btn_w, btn_h)  # position save button below input
            pygame.draw.rect(surf, ACCENT_BLUE, save_btn, border_radius=6)  # draw save button background
            surf.blit(font_txt.render("save", True, WHITE), font_txt.render("save", True, WHITE).get_rect(center=save_btn.center))  # draw button label

            if hasattr(self, "_save_time") and now - self._save_time < 2000:  # display confirmation when preset was recently saved
                ok = font_txt.render("Preset saved!", True, PATH_COLOUR)  # render confirmation message
                surf.blit(ok, ok.get_rect(centerx=inner.centerx, centery=save_btn.bottom + 25))  # position message near button

            self._save_btn_rect = save_btn  # store save button rectangle for event handling
            self._text_box_rect = box  # store text box rectangle for event handling
            return  # finish drawing save preset view

        if self.selected_action == "Load preset":  # handle preset loading view
            if not PRESETS:  # check whether any presets exist
                msg = font_txt.render("No presets saved this session.", True, BLACK)  # render message indicating absence of presets
                surf.blit(msg, msg.get_rect(center=inner.center))  # center message within preview area
                return  # finish drawing when no presets exist

            self._preset_rects: list[tuple[pygame.Rect, dict]] = []  # prepare list to associate preset buttons with data
            btn_w, btn_h = inner.w - 60, 40  # define button dimensions for presets
            y_cursor = inner.y + 50  # initialise vertical cursor for button placement
            for preset in PRESETS:  # iterate through saved presets
                rect = pygame.Rect(inner.centerx - btn_w // 2, y_cursor, btn_w, btn_h)  # position button for each preset
                pygame.draw.rect(surf, ACCENT_BLUE, rect, border_radius=6)  # draw preset button background
                surf.blit(font_txt.render(preset["name"], True, WHITE), font_txt.render(preset["name"], True, WHITE).get_rect(center=rect.center))  # render preset name
                self._preset_rects.append((rect, preset))  # store rectangle and preset for event handling
                y_cursor += btn_h + 12  # advance cursor for next button
            return  # finish drawing load preset view

        if self.selected_action == "Open-Source Code":  # handle view for opening GitHub repository
            btn_w, btn_h = 220, 50  # define dimensions for GitHub button
            github_btn = pygame.Rect(inner.centerx - btn_w // 2, inner.centery - btn_h // 2, btn_w, btn_h)  # position GitHub button centrally
            pygame.draw.rect(surf, ACCENT_BLUE, github_btn, border_radius=10)  # draw GitHub button background
            label = font_txt.render("View on GitHub", True, WHITE)  # render button label text
            surf.blit(label, label.get_rect(center=github_btn.center))  # center label within button
            self._github_btn_rect = github_btn  # store button rectangle for event handling
            return  # finish drawing GitHub link view

    # ────────────────────────────────────────────────────────────
    # master event router returns false when modal should close
    # ────────────────────────────────────────────────────────────
    def handle(self, ev: pygame.event.Event) -> bool:
        global seed_pending, seed_control, PATH_COLOUR, FRONTIER_COLOUR, pending_preset  # access global state variables that may be modified

        if ev.type == pygame.MOUSEWHEEL:  # respond to scroll wheel events
            self.scroll = max(0, min(self.max_scroll, self.scroll - ev.y * 40))  # adjust scroll offset within bounds
            return True  # keep modal open after handling scroll

        if ev.type == pygame.MOUSEBUTTONDOWN and self.close_rect.collidepoint(ev.pos):  # detect clicks on the close button
            return False  # signal caller to close the modal

        if ev.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):  # handle mouse button events for section buttons
            for sec in reversed(self._flat):  # iterate in reverse to prioritize topmost elements
                if sec.button.handle(ev):  # check whether the event activates a button
                    if sec.is_dropdown:  # toggle dropdown sections on click
                        sec.toggle()  # change expansion state
                    else:  # handle leaf section selection
                        self.selected_action = sec.label_base  # store selected action label
                        self.input_active = False  # reset text input focus
                        self.input_text = ""  # clear text buffer
                    return True  # keep modal open after handling event

        px, py = self.rect.x + self.left_w, self.rect.y + self.header_h  # determine preview area origin
        preview_rect = pygame.Rect(px, py, self.right_w, self.h - self.header_h)  # define preview area rectangle
        inner = preview_rect.inflate(-20, -20)  # define inner rectangle excluding padding

        if (
            self.selected_action in ("Maze solution", "Frontier search")
            and ev.type == pygame.MOUSEBUTTONDOWN
        ):  # handle colour picker clicks
            cols = self.palette_cols  # use defined column count
            rows = math.ceil(len(self.palette) / cols)  # calculate number of rows
            cell = min((inner.w - 10) // cols, (inner.h - 50) // rows)  # determine swatch size
            for idx, col in enumerate(self.palette):  # iterate over colours
                cx, cy = idx % cols, idx // cols  # compute grid position for each colour
                rect = pygame.Rect(inner.x + 5 + cx * cell, inner.y + 40 + cy * cell, cell - 4, cell - 4)  # compute swatch rectangle
                if rect.collidepoint(ev.pos):  # check if user clicked this swatch
                    if self.selected_action == "Maze solution":  # update solution colour when relevant
                        PATH_COLOUR = col  # apply selected colour to path rendering
                    else:  # update frontier colour when selecting frontier search colour
                        FRONTIER_COLOUR = col  # apply selected colour to frontier rendering
                    self.selected_colours[self.selected_action] = col  # update stored selection for highlight
                    break  # stop checking additional swatches once matched
            return True  # keep modal open after handling colour selection

        if self.selected_action == "set Seed":  # handle seed input events
            box = getattr(self, "_seed_box_rect", None)  # retrieve stored text box rectangle
            if ev.type == pygame.MOUSEBUTTONDOWN:  # detect mouse clicks
                self.input_active = box.collidepoint(ev.pos) if box else False  # activate input when clicking inside box
                return True  # keep modal open regardless of click result

            if ev.type == pygame.KEYDOWN and self.input_active:  # process key presses while input is active
                if ev.key == pygame.K_RETURN and self.input_text.isdigit():  # apply seed on Enter when numeric
                    seed_pending = int(self.input_text)  # store pending seed
                    seed_control["fixed_seed"] = seed_pending  # lock seed for deterministic generation
                    self.input_text = ""  # clear input buffer
                    self.input_active = False  # remove focus from input
                elif ev.key == pygame.K_BACKSPACE:  # handle backspace for deletion
                    self.input_text = self.input_text[:-1]  # remove last character
                elif ev.unicode.isprintable():  # append printable characters to input
                    self.input_text += ev.unicode  # update text buffer with new character
                return True  # keep modal open after handling key input

        if self.selected_action == "Reset Seed" and ev.type == pygame.MOUSEBUTTONDOWN:  # handle reset seed clicks
            btn = pygame.Rect(inner.centerx - 80, inner.y + 50, 160, 40)  # define click area for reset button
            if btn.collidepoint(ev.pos):  # check whether click occurs inside button
                seed_control["fixed_seed"] = None  # clear fixed seed override
                self.reset_time = pygame.time.get_ticks()  # store current time for confirmation message
            return True  # keep modal open after handling event

        if self.selected_action == "save preset":  # handle events in save preset view
            box = getattr(self, "_text_box_rect", None)  # retrieve input box rectangle
            save_btn = getattr(self, "_save_btn_rect", None)  # retrieve save button rectangle

            if ev.type == pygame.MOUSEBUTTONDOWN:  # handle mouse clicks in save preset view
                if box and box.collidepoint(ev.pos):  # detect clicks inside input box
                    self.input_active = True  # focus text input
                    return True  # keep modal open after focus change
                if save_btn and save_btn.collidepoint(ev.pos):  # detect clicks on save button
                    name = self.input_text.strip()  # trim whitespace from input text
                    if name:  # proceed only when name is non-empty
                        PRESETS.append({
                            "name": name,
                            "size": maze["gw"],
                            "seed": last_seed,
                            "path": PATH_COLOUR,
                            "front": FRONTIER_COLOUR,
                        })  # append new preset with current settings
                        self._save_time = pygame.time.get_ticks()  # record save timestamp for confirmation display
                        self.input_text = ""  # clear input buffer after saving
                        self.input_active = False  # remove focus from input box
                    return True  # keep modal open after handling click

            if ev.type == pygame.KEYDOWN and self.input_active:  # handle keyboard input for preset name
                if ev.key == pygame.K_BACKSPACE:  # delete last character on backspace
                    self.input_text = self.input_text[:-1]  # update input buffer
                elif ev.unicode.isprintable():  # append printable characters
                    self.input_text += ev.unicode  # update buffer with typed character
                return True  # keep modal open after handling key event

        if self.selected_action == "Load preset" and ev.type == pygame.MOUSEBUTTONDOWN:  # handle preset loading clicks
            for rect, preset in getattr(self, "_preset_rects", []):  # iterate through stored preset buttons
                if rect.collidepoint(ev.pos):  # detect click on a preset button
                    pending_preset = preset.copy()  # copy preset data for application after modal closes
                    return False  # request modal closure to apply preset
            return True  # keep modal open if no preset was activated

        if self.selected_action == "Open-Source Code" and ev.type == pygame.MOUSEBUTTONDOWN:  # handle GitHub button clicks
            btn_w, btn_h = 220, 50  # reconstruct button dimensions for hit detection
            github_btn = pygame.Rect(inner.centerx - btn_w // 2, inner.centery - btn_h // 2, btn_w, btn_h)  # recreate button rectangle
            if github_btn.collidepoint(ev.pos):  # check for clicks inside the GitHub button
                webbrowser.open_new_tab("https://github.com/LostSyntax21/A-Level-computer-Science-NEA")  # open repository in default browser
            return True  # keep modal open after handling the click

        return True  # default to keeping modal open when events are not handled specially

class HelpModal:  # define separate modal for tutorial/help content
    def __init__(self) -> None:  # initialise help modal geometry, fonts, and content
        self.full_w = int(MAZE_W * 0.9)  # set help modal width to 90% of maze width
        self.h = int(MAZE_H * 0.8)  # set help modal height to 80% of maze height
        self.rect = pygame.Rect(  # create rectangle describing help modal position and size
            (TOTAL_W - self.full_w) // 2,
            (TOTAL_H - self.h) // 2,
            self.full_w,
            self.h,
        )

        self.header_h = 54  # define header height for the help modal

        preferred = "Segoe UI"  # specify preferred UI font family
        fallback = "Arial"  # specify fallback font if preferred is unavailable
        self.font_title = pygame.font.SysFont(preferred, 34, bold=True) or pygame.font.SysFont(fallback, 34, bold=True)  # initialise title font
        self.font_h2 = pygame.font.SysFont(preferred, 22, bold=True) or pygame.font.SysFont(fallback, 22, bold=True)  # initialise subsection font
        self.font_txt = pygame.font.SysFont(preferred, 18) or pygame.font.SysFont(fallback, 18)  # initialise body text font
        self.close_rect = pygame.Rect(  # define rectangle for close button area
            self.rect.right - self.header_h,
            self.rect.y,
            self.header_h,
            self.header_h,
        )

        self.TEXT_COLOUR = (30, 30, 30)  # set body text colour to a soft dark grey
        self.HEADING_COLOUR = ACCENT_BLUE  # set heading colour to accent blue
        self.SHADOW_ALPHA = 110  # set alpha transparency for text shadows
        self.line_mult_body = 1.30  # set line height multiplier for body text
        self.line_mult_head = 1.15  # set line height multiplier for headings

        self.scroll = 0  # initialise scroll offset for help content
        self.max_scroll = 0  # initialise maximum scroll extent

        self._build_text_content()  # populate content structure describing help text
        self._prepare_surfaces()  # render text surfaces and compute layout metrics

    def _build_text_content(self) -> None:
        """build the text content to show (list of (kind, text)) where kind is 'h1','h2','p','li'."""
        self.content = [
            ("h1", "Tutorial:"),
            ("p", "This application demonstrates weighted-randomised Kruskal maze generation and visual pathfinding algorithms."),
            ("p", "Intended as a learning tool to help teachers and students observe and understand how different algorithms explore and solve mazes."),
            ("p", "For teachers, students and learners who want an interactive, visual way to compare maze-generation and pathfinding algorithms."),
            ("h2", "What are the algorithms used?"),
            ("li", "DFS — Depth-First Search: explores deeply down branches; useful to visualize long path exploration."),
            ("li", "BFS — Breadth-First Search: expands level by level and finds shortest paths in unweighted mazes."),
            ("li", "Dijkstra — Shortest-path via a priority queue: guarantees shortest path using non-negative costs."),
            ("li", "A* — Heuristic-guided search: like Dijkstra but uses a heuristic (Manhattan) to reach the goal faster."),
            ("li", "Bidirectional — Two-front searches: runs from start & goal and meets in the middle to reduce work."),
            ("h2", "How to change the maze size?"),
            ("p", "use the 'Maze Size' slider on the left panel. Drag the knob or click the bar; changes apply automatically when the generator is idle."),
            ("h2", "settings sections:"),
            ("li", "Export Maze + Solve — save the current maze image and solution."),
            ("li", "Seed -> set Seed / Export Seed / Reset Seed — control deterministic generation for repeatable examples."),
            ("li", "Customise Colours — pick colours for the maze solution and the search frontier so visual comparisons are clear."),
            ("li", "Custom Presets — save / Load presets for quick classroom examples within the session."),
            ("li", "Open-Source Code — view the repository for lesson plans, source and reproducible setups."),
            ("h2", "Tips:"),
            ("p", "Try different seeds and sizes side-by-side to show how generator randomness and scale affect algorithm behaviour. use the 'Pause' and 'Solve' controls to step through algorithms at a comfortable pace."),
        ]  # store sequence of headings, paragraphs, and list items for rendering

    def _wrap_text(self, text: str, font: pygame.font.Font, max_width: int) -> list[str]:
        """Simple word-wrap returning list of lines."""
        words = text.split()  # split input text into words
        lines = []  # initialise list to accumulate wrapped lines
        cur = ""  # initialise current line buffer
        for w in words:  # iterate through each word
            test = cur + (" " if cur else "") + w  # form candidate line including next word
            if font.size(test)[0] <= max_width:  # check if candidate fits within width
                cur = test  # append word to current line
            else:  # if candidate exceeds width, finalize current line
                if cur:
                    lines.append(cur)  # add completed line to list
                cur = w  # start new line with current word
        if cur:
            lines.append(cur)  # append remaining text as final line
        return lines  # return wrapped lines

    def _prepare_surfaces(self) -> None:
        """render text to surfaces and compute max_scroll. Each item stores (surf, shadow_surf, y_offset)."""
        px, py = self.rect.x + 24, self.rect.y + self.header_h + 12  # define inner content origin with padding
        pw, ph = self.full_w - 48, self.h - self.header_h - 32  # define inner content dimensions accounting for padding
        self.inner_rect = pygame.Rect(px, py, pw, ph)  # create rectangle for scrollable content area

        xpad = 14  # set horizontal padding for text inside inner rectangle
        text_w = self.inner_rect.w - xpad * 2  # compute maximum line width for text rendering

        self._rendered = []  # initialise list to store rendered text surfaces and metadata
        y = 0  # initialise vertical offset for text layout
        gap_h = 12  # define base vertical gap between content blocks

        for kind, text in self.content:  # iterate through structured content entries
            if kind == "h1":  # handle top-level heading rendering
                surf = self.font_title.render(text, True, self.HEADING_COLOUR)  # render heading text
                shadow = self.font_title.render(text, True, (0, 0, 0))  # render shadow version of heading
                shadow.set_alpha(self.SHADOW_ALPHA)  # apply transparency to shadow surface
                self._rendered.append((surf, shadow, y, "h1"))  # store surfaces with position and type
                y += int(surf.get_height() * self.line_mult_head) + gap_h * 1.5  # advance y-position accounting for spacing

            elif kind == "h2":  # handle subheading rendering
                surf = self.font_h2.render(text, True, self.HEADING_COLOUR)  # render subheading text
                shadow = self.font_h2.render(text, True, (0, 0, 0))  # render shadow for subheading
                shadow.set_alpha(self.SHADOW_ALPHA)  # set shadow transparency
                self._rendered.append((surf, shadow, y, "h2"))  # record rendered surfaces and metadata
                y += int(surf.get_height() * self.line_mult_head) + gap_h  # update y-position after subheading

            elif kind == "p":  # handle paragraph rendering
                lines = self._wrap_text(text, self.font_txt, text_w)  # wrap paragraph text into lines
                for ln in lines:  # render each wrapped line
                    surf = self.font_txt.render(ln, True, self.TEXT_COLOUR)  # render line in body text colour
                    shadow = self.font_txt.render(ln, True, (0, 0, 0))  # render shadow for line
                    shadow.set_alpha(self.SHADOW_ALPHA)  # apply transparency to shadow
                    self._rendered.append((surf, shadow, y, "p"))  # store line surfaces with metadata
                    y += int(surf.get_height() * self.line_mult_body)  # advance y-position for next line
                y += gap_h  # add extra spacing after paragraph

            elif kind == "li":  # handle list item rendering
                bullet_prefix = "• "  # define bullet prefix symbol
                lines = self._wrap_text(bullet_prefix + text, self.font_txt, text_w)  # wrap list item text
                for i, ln in enumerate(lines):  # render each wrapped line in the list item
                    surf = self.font_txt.render(ln, True, self.TEXT_COLOUR)  # render list text
                    shadow = self.font_txt.render(ln, True, (0, 0, 0))  # render shadow for list line
                    shadow.set_alpha(self.SHADOW_ALPHA)  # apply transparency to shadow
                    self._rendered.append((surf, shadow, y, "li"))  # store list item line data
                    y += int(surf.get_height() * self.line_mult_body)  # advance position for subsequent lines
                y += int(gap_h / 2)  # add slight spacing after list item

        self.content_h = y  # store total height of rendered content
        self.max_scroll = max(0, self.content_h - self.inner_rect.h + 10)  # calculate scrollable range given content height

    def draw(self, surf: pygame.Surface) -> None:  # render help modal and its contents
        overlay = pygame.Surface((TOTAL_W, TOTAL_H), pygame.SRCALPHA)  # create translucent overlay for dimming background
        overlay.fill((0, 0, 0, MODAL_OVERLAY_ALPHA))  # fill overlay with semi-transparent black
        surf.blit(overlay, (0, 0))  # draw overlay on main surface

        pygame.draw.rect(surf, MODAL_BG, self.rect, border_radius=12)  # draw help modal background
        hdr = pygame.Rect(self.rect.x, self.rect.y, self.full_w, self.header_h)  # define header rectangle
        pygame.draw.rect(surf, MODAL_HEADER_BG, hdr, border_top_left_radius=12, border_top_right_radius=12)  # draw header area

        title_surf = self.font_title.render("Tutorial", True, WHITE)  # render help modal title text
        surf.blit(title_surf, (hdr.x + 20, hdr.y + (self.header_h - title_surf.get_height()) // 2))  # position title vertically centered

        close_font = pygame.font.SysFont(None, 32, bold=True)  # prepare font for close button label
        surf.blit(close_font.render("X", True, WHITE), close_font.render("X", True, WHITE).get_rect(center=self.close_rect.center))  # draw close button label

        div_y = hdr.bottom - 2  # calculate y-position for subtle divider line
        pygame.draw.rect(surf, (60, 60, 60), (self.rect.x + 16, div_y, self.full_w - 32, 2), border_radius=1)  # draw divider beneath header

        pygame.draw.rect(surf, DARK_GREY, self.inner_rect.inflate(12, 12), border_radius=10)  # draw outer card shadow behind content area
        pygame.draw.rect(surf, LIGHT_GREY, self.inner_rect, border_radius=8)  # draw inner content area background

        prev_clip = surf.get_clip()  # save current clipping region
        surf.set_clip(self.inner_rect)  # restrict drawing to inner content area

        base_x = self.inner_rect.x + 18  # set base x-position for text rendering
        bullet_indent = 8  # define indent offset for bullet points (unused but retained for clarity)

        for surf_txt, shadow_txt, yoff, typ in self._rendered:  # iterate over pre-rendered text entries
            ypos = self.inner_rect.y + 12 + yoff - self.scroll  # compute vertical position accounting for scroll

            if ypos < self.inner_rect.y - 100 or ypos > self.inner_rect.bottom + 100:  # skip rendering text far outside viewport
                continue  # skip to next entry when outside visible range

            surf.blit(shadow_txt, (base_x + 1, ypos + 1))  # draw drop shadow slightly offset from text
            surf.blit(surf_txt, (base_x, ypos))  # draw main text atop shadow

        surf.set_clip(prev_clip)  # restore previous clipping region

        if self.content_h > self.inner_rect.h:  # draw scrollbar when content overflows
            sb_x = self.inner_rect.right - 8  # set scrollbar x-position near right edge
            sb_h = max(30, int(self.inner_rect.h * (self.inner_rect.h / self.content_h)))  # compute scrollbar height proportional to visible area
            max_movable = self.inner_rect.h - sb_h  # determine maximum scrollbar travel distance
            pos = int((self.scroll / max(1, self.max_scroll)) * max_movable) if self.max_scroll else 0  # map scroll offset to scrollbar position
            pygame.draw.rect(surf, (210, 210, 210), (sb_x, self.inner_rect.y + pos, 8, sb_h), border_radius=4)  # draw scrollbar indicator

    def handle(self, ev: pygame.event.Event) -> bool:  # process input events for the help modal
        if ev.type == pygame.MOUSEWHEEL:  # handle mouse wheel scrolling
            self.scroll = max(0, min(self.max_scroll, self.scroll - ev.y * 48))  # adjust scroll offset within allowed range
            return True  # keep modal open after scrolling

        if ev.type == pygame.MOUSEBUTTONDOWN and self.close_rect.collidepoint(ev.pos):  # detect clicks on close button
            return False  # signal caller to close the help modal

        return True  # keep modal open for other events

# ──────────────────────────────────────────────────────────────────
#  dsu helpers (disjoint-set union also called union-find)
#  used by kruskal maze generator to test if two cells are connected
# ──────────────────────────────────────────────────────────────────
def uf_find(c: int) -> int:
    """
    returns the id of the root set containing c
    path compression flattens the forest as we climb which speeds up later calls
    """
    while len(UF) <= c:
        UF.append(-1)           # grow array lazily so indices are valid
    s = c                       # remember start for path compression
    while UF[c] >= 0:           # climb until negative value marker = root
        c = UF[c]
    while UF[s] >= 0 and UF[s] != c:   # second pass rewires nodes directly to root
        n = UF[s]
        UF[s] = c
        s = n
    return c


def uf_union(i: int, j: int) -> bool:
    """
    merges two sets by size
    returns true when a merge happened and false when cells were already connected
    """
    i, j = uf_find(i), uf_find(j)
    if i == j:
        return False
    if UF[i] < UF[j]:           # sizes are stored as negative so smaller abs = bigger set
        i, j = j, i
    UF[j] += UF[i]              # add sizes
    UF[i] = j                   # parent pointer
    return True


# ──────────────────────────────────────────────────────────────────
#  maze wall helpers
#  allow lookup of neighbouring walls and update bucket type metadata
# ──────────────────────────────────────────────────────────────────
def get_wall(x: int, y: int, horiz: bool, gw: int, gh: int):
    """returns wall dict at (x,y) orientation or none when outside grid"""
    if 0 <= x < gw and 0 <= y < gh:
        return WALLS_BY_IDX[(y * gw + x) * 2 + (0 if horiz else 1)]
    return None

def get_neigh_wall(w: dict, n: int, gw: int, gh: int):
    """
    returns one of six neighbouring walls around wall w
    index n chooses which of the pre-baked offset patterns to apply
    """
    H = [(0, -1, False), (0, -1, True), (1, -1, False),
         (0, 0, False), (0, 1, True), (1, 0, False)]  # define neighbor offsets for horizontal walls
    V = [(-1, 0, True), (-1, 0, False), (-1, 1, True),
         (0, 0, True), (1, 0, False), (0, 1, True)]  # define neighbor offsets for vertical walls
    dx, dy, hz = (H if w["dr"] else V)[n]  # select correct offset tuple based on wall orientation
    return get_wall(w["x"] + dx, w["y"] + dy, hz, gw, gh)  # fetch neighboring wall using computed coordinates

def wall_end_type(w1, w2, w3):
    """
    helper that classifies how many of the three input walls are already removed
    returns 0 1 or 2 which later combine into 0-8 bucket id
    """
    if w1 and w1["clr"]:
        if (w2 and w2["clr"]) or (w3 and w3["clr"]):
            return 2
        return 1
    if w3 and w3["clr"]:
        if w2 and w2["clr"]:
            return 2
        return 1
    return 0

def update_wtype(w, gw, gh):
    """updates wall bucket index when neighbours change then pushes into correct queue"""
    t1 = wall_end_type(
        get_neigh_wall(w, 0, gw, gh),
        get_neigh_wall(w, 1, gw, gh),
        get_neigh_wall(w, 2, gw, gh),
    )
    t2 = wall_end_type(
        get_neigh_wall(w, 3, gw, gh),
        get_neigh_wall(w, 4, gw, gh),
        get_neigh_wall(w, 5, gw, gh),
    )
    new = t1 * 3 + t2
    if new > w["typ"]:
        w["typ"] = new
        push_rand(WALL_Q[new], w)

# ──────────────────────────────────────────────────────────────────
#  draw helpers
#  single routine that converts maze coordinates into pixel rects
# ──────────────────────────────────────────────────────────────────
def fill_cell(
    x: int, y: int, wx: int, wy: int, col,
    surf: pygame.Surface, gw: int, gh: int,
) -> None:
    """
    paints one maze logical cell or wall section with colour col
    wx/wy say whether the target is a vertical or horizontal wall strip
    cell size and offset values are pre-computed in reset()
    """
    wx += 1
    wy += 1
    x += wx >> 1
    y += wy >> 1
    wx &= 1
    wy &= 1
    sx = (x * CELL_SIZE) + (WALL_PX if wx else 0)
    ex = (x + 1) * CELL_SIZE if wx else sx + WALL_PX
    sy = (y * CELL_SIZE) + (WALL_PX if wy else 0)
    ey = (y + 1) * CELL_SIZE if wy else sy + WALL_PX
    pygame.draw.rect(
        surf,
        col,
        pygame.Rect(OFFSET_X + sx, OFFSET_Y + sy, ex - sx, ey - sy),
    )

# ──────────────────────────────────────────────────────────────────
#  maze generator (weighted random kruskal)
#  repeatedly pops walls based on bucket probability until all cells connect
# ──────────────────────────────────────────────────────────────────
def try_wall(w, surf, gw, gh):
    """attempts to remove wall w and returns true when successful"""
    if w["clr"]:
        return False
    c1 = w["y"] * gw + w["x"]
    c2 = c1 + (1 if w["dr"] else gw)
    if not uf_union(c1, c2):
        return False                  # would create cycle
    w["clr"] = True
    fill_cell(
        w["x"], w["y"],
        1 if w["dr"] else 0, 0 if w["dr"] else 1,
        WHITE, surf, gw, gh,
    )
    for k in range(6):                # neighbouring walls must update type
        n = get_neigh_wall(w, k, gw, gh)
        if n:
            update_wtype(n, gw, gh)
    return True


def step_gen(surf, gw, gh) -> bool:
    """
    performs one generator timestep
    picks bucket proportional to weight then random wall inside
    returns false when no walls remain so maze is complete
    """
    total = sum(len(WALL_Q[i]) * WEIGHTS[i] for i in range(9))
    if total == 0:
        return False
    wval = random.random() * total
    for i in range(9):
        bucket = len(WALL_Q[i]) * WEIGHTS[i]
        if wval < bucket:
            q = i
            break
        wval -= bucket
    if not WALL_Q[q]:                 # race condition guard
        return True
    w = WALL_Q[q].pop()
    if w and w["typ"] == q and try_wall(w, surf, gw, gh):
        ui["next"] += DELAY_FACTOR * (20 - SPEED_CONTROL) * 250 / (gw * gh)
    return True

# ──────────────────────────────────────────────────────────────────
#  solver helpers
#  there are multiple algorithms that share neighbour generation
# ──────────────────────────────────────────────────────────────────
DIRS = [(0, -1, -1), (1, 0, 0), (-1, 0, -2), (0, 1, 1)]  # dx dy index tweak


def neighbours(cx, cy, gw, gh):
    """yields reachable neighbour cells from (cx,cy) by checking if the separating wall is open"""
    row = (cy * gw + cx) * 2
    wdiff = [-gw * 2 + 1, 0, -2, 1]
    for d, (dx, dy, _) in enumerate(DIRS):
        nx, ny = cx + dx, cy + dy
        if not (0 <= nx < gw and 0 <= ny < gh):
            continue
        w = WALLS_BY_IDX[row + wdiff[d]]
        if w and w["clr"]:
            yield nx, ny

# ──────────────────────────────────────────────────────────────────
#  solver initialisation
#  prepares dictionaries depending on chosen algorithm name
# ──────────────────────────────────────────────────────────────────
def init_solver(algo: str, surf, gw, gh) -> None:
    """
    fills solve{} with fields used by each algorithm type
    also highlights entrance cell so user sees start point
    """
    solve.clear()
    sx, sy, gx, gy = maze["start_x"], 0, maze["finish_x"], gh - 1
    solve.update(algo=algo, goal=(gx, gy), phase="search")
    ui["next"] = pygame.time.get_ticks()

    # single frontier algorithms
    if algo in ("BFS", "DFS", "Dijkstra", "A*"):
        solve["visited"] = {(sx, sy)}
        solve["parent"]  = {}
        fill_cell(sx, sy, 0, 0, PATH_COLOUR, surf, gw, gh)

        if algo == "BFS":
            solve["frontier"] = deque([(sx, sy)])
            solve["depth"]    = {(sx, sy): 0}
        elif algo == "DFS":
            solve["frontier"] = [(sx, sy)]
        else:                             # dijkstra or a*
            pq: list[tuple[int, int, int, int]] = []
            h = 0 if algo == "Dijkstra" else abs(gx - sx) + abs(gy - sy)
            heapq.heappush(pq, (h, 0, sx, sy))
            solve["frontier"] = pq
            solve["cost"]     = {(sx, sy): 0}
            solve["_push_id"] = 0
        return

    # bidirectional bfs
    if algo == "Bidirectional":
        solve["frontier_f"] = deque([(sx, sy)])
        solve["frontier_b"] = deque([(gx, gy)])
        solve["visited_f"]  = {(sx, sy)}
        solve["visited_b"]  = {(gx, gy)}
        solve["parent"]     = {}
        solve["parent_b"]   = {}
        fill_cell(sx, sy, 0, 0, PATH_COLOUR, surf, gw, gh)
        fill_cell(gx, gy, 0, 0, PATH_COLOUR, surf, gw, gh)
        return

    raise ValueError(algo)

# ──────────────────────────────────────────────────────────────────
#  solver dispatcher
#  picks correct step function based on phase and algo
# ──────────────────────────────────────────────────────────────────
def step_solver(surf, gw, gh) -> bool:
    algo = solve["algo"]
    if algo == "Bidirectional":
        fn = _bidirectional_expand if solve["phase"] == "search" else _solver_traceback
    else:
        fn = _legacy_expand if solve["phase"] == "search" else _solver_traceback
    return fn(surf, gw, gh)

# ──────────────────────────────────────────────────────────────────
#  individual expanders
#  they colour cells as they are discovered then enqueue new ones
# ──────────────────────────────────────────────────────────────────
def _bidirectional_expand(surf, gw, gh) -> bool:
    if not solve["frontier_f"] or not solve["frontier_b"]:
        return False  # perfect maze should never exhaust both without meeting

    # process whichever frontier is smaller to balance work
    forward       = len(solve["frontier_f"]) <= len(solve["frontier_b"])
    frontier      = solve["frontier_f"] if forward else solve["frontier_b"]
    visited_this  = solve["visited_f"] if forward else solve["visited_b"]
    visited_other = solve["visited_b"] if forward else solve["visited_f"]
    parent_this   = solve["parent"] if forward else solve["parent_b"]

    cx, cy = frontier.popleft()
    for nx, ny in neighbours(cx, cy, gw, gh):
        if (nx, ny) in visited_this:
            continue
        visited_this.add((nx, ny))
        parent_this[(nx, ny)] = (cx, cy)
        fill_cell(nx, ny, 0, 0, FRONTIER_COLOUR, surf, gw, gh)

        if (nx, ny) in visited_other:          # meet in middle -> switch to trace
            meet = (nx, ny)
            cur = meet
            while cur in solve["parent_b"]:
                nxt = solve["parent_b"][cur]
                solve["parent"][nxt] = cur
                cur = nxt
            solve["cursor"] = solve["goal"]
            solve["phase"]  = "trace"
            return True

        frontier.append((nx, ny))

    ui["next"] += DELAY_FACTOR * 10
    return True


def _legacy_expand(surf, gw, gh) -> bool:
    algo = solve["algo"]
    gx, gy = solve["goal"]
    col = FRONTIER_COLOUR

    # pick pop method per algo
    if algo == "BFS":
        if not solve["frontier"]:
            return False
        cx, cy = solve["frontier"].popleft()

    elif algo == "DFS":
        if not solve["frontier"]:
            return False
        cx, cy = solve["frontier"].pop()

    elif algo in ("Dijkstra", "A*"):
        if not solve["frontier"]:
            return False
        _, cost, cx, cy = heapq.heappop(solve["frontier"])

    else:
        return False

    # goal reached -> begin back-tracing
    if (cx, cy) == (gx, gy):
        solve["phase"] = "trace"
        solve["cursor"] = (cx, cy)
        return True

    for nx, ny in neighbours(cx, cy, gw, gh):
        if (nx, ny) in solve["visited"]:
            continue
        solve["visited"].add((nx, ny))
        solve["parent"][(nx, ny)] = (cx, cy)
        fill_cell(nx, ny, 0, 0, col, surf, gw, gh)

        if algo == "BFS":
            solve["frontier"].append((nx, ny))
            solve["depth"][(nx, ny)] = solve["depth"][(cx, cy)] + 1
        elif algo == "DFS":
            solve["frontier"].append((nx, ny))
        else:  # dijkstra or a*
            new_cost = solve["cost"][(cx, cy)] + 1
            solve["cost"][(nx, ny)] = new_cost
            h = 0 if algo == "Dijkstra" else abs(gx - nx) + abs(gy - ny)
            solve["_push_id"] += 1
            heapq.heappush(solve["frontier"], (new_cost + h, new_cost, nx, ny))

    ui["next"] += DELAY_FACTOR * 10
    return True

# ──────────────────────────────────────────────────────────────────
#  traceback draws green path after search is done
# ──────────────────────────────────────────────────────────────────
def _solver_traceback(surf, gw, gh) -> bool:
    x, y = solve["cursor"]
    if (x, y) == (maze["start_x"], 0):
        fill_cell(x, y, 0, 0, PATH_COLOUR, surf, gw, gh)
        return False

    px, py = solve["parent"][(x, y)]
    dx = 0 if x == px else (1 if px > x else -1)
    dy = 0 if y == py else (1 if py > y else -1)

    cx, cy = x, y
    while True:
        fill_cell(cx, cy, 0, 0, PATH_COLOUR, surf, gw, gh)
        if (cx, cy) == (px, py):
            break
        cx += dx
        cy += dy

    solve["cursor"] = (px, py)
    ui["next"] += DELAY_FACTOR * 10
    return True

# ──────────────────────────────────────────────────────────────────
#  reset routine builds a fresh maze and clears solver + ui state
# ──────────────────────────────────────────────────────────────────
def reset(screen, cells: int) -> None:
    """
    recreates global structures for a new maze of given size
    handles seed selection entrances wall creation and presets timing values
    """
    global UF, WALL_Q, WALLS_BY_IDX, CELL_SIZE, OFFSET_X, OFFSET_Y, draw_surf
    global seed_pending, last_seed

    # choose seed priority: pending -> fixed -> random
    if seed_pending is not None:
        seed = seed_pending
        seed_control["fixed_seed"] = seed
    elif seed_control["fixed_seed"] is not None:
        seed = seed_control["fixed_seed"]
    else:
        seed = random.randrange(sys.maxsize)
    random.seed(seed)
    last_seed = seed
    seed_pending = None

    # wipe previous state
    maze.clear()
    solve.clear()
    ui.clear()
    UF.clear()

    # maze geometry and entrances
    gw = gh = cells
    maze.update(gw=gw, gh=gh, start_x=rand(gw), finish_x=rand(gw))

    UF = []
    WALL_Q = [[] for _ in range(9)]
    WALLS_BY_IDX = []

    CELL_SIZE = min((MAZE_W - WALL_PX) / gw, (MAZE_H - WALL_PX) / gh)
    maze_w = gw * CELL_SIZE + WALL_PX
    maze_h = gh * CELL_SIZE + WALL_PX
    OFFSET_X = PANEL_WIDTH + (MAZE_W - maze_w)
    OFFSET_Y = (MAZE_H - maze_h) // 2

    # create off-screen canvas and paint background
    draw_surf = pygame.Surface((TOTAL_W, TOTAL_H))
    draw_surf.fill(BLACK)
    pygame.draw.rect(draw_surf, GREY, (PANEL_WIDTH, 0, MAZE_W, MAZE_H))

    # carve entrances
    fill_cell(maze["start_x"], 0,       0, -1, WHITE, draw_surf, gw, gh)
    fill_cell(maze["finish_x"], gh - 1, 0,  1, WHITE, draw_surf, gw, gh)

    # initialise cell grid and populate wall queues
    for y in range(gh):
        for x in range(gw):
            fill_cell(x, y, 0, 0, WHITE, draw_surf, gw, gh)
            # right wall
            WALLS_BY_IDX.append(
                None if x == gw - 1 else {"x": x, "y": y, "dr": True,  "typ": 0, "clr": False}
            )
            if x < gw - 1:
                push_rand(WALL_Q[0], WALLS_BY_IDX[-1])
            # bottom wall
            WALLS_BY_IDX.append(
                None if y == gh - 1 else {"x": x, "y": y, "dr": False, "typ": 0, "clr": False}
            )
            if y < gh - 1:
                push_rand(WALL_Q[0], WALLS_BY_IDX[-1])

    ui.update(
        mode="generation", running=True, algo="BFS", allow_slider=True,
        fn=step_gen, next=pygame.time.get_ticks(),
    )

# ──────────────────────────────────────────────────────────────────
#  tiny back-tick console for power-user seed commands
# ──────────────────────────────────────────────────────────────────
class Console:
    """minimal in-game console toggled with the backquote key"""

    def __init__(self) -> None:
        self.active = False
        self.text   = ""
        self.font   = pygame.font.SysFont(None, 20)
        self.bg     = pygame.Surface((MAZE_W, 30))
        self.bg.fill(DARK_GREY)

    def toggle(self) -> None:
        self.active = not self.active
        self.text = ""

    def handle_event(self, ev: pygame.event.Event) -> bool:
        """
        intercepts key events when console open
        supports set_seed reset_seed and export_seed
        """
        global seed_pending, seed_control
        if ev.type != pygame.KEYDOWN:
            return False

        if ev.key == pygame.K_BACKQUOTE:
            self.toggle()
            return True

        if not self.active:
            return False

        if ev.key == pygame.K_RETURN:
            cmd = self.text.strip().split()
            if cmd and cmd[0] == "set_seed" and len(cmd) == 2 and cmd[1].isdigit():
                seed_pending = int(cmd[1])
                seed_control["fixed_seed"] = seed_pending
                print(f"[console] seed set to {seed_pending}")
            elif cmd and cmd[0] == "reset_seed":
                seed_control["fixed_seed"] = None
                print("[console] seed control reset")
            elif cmd and cmd[0] == "export_seed":
                print(f"[console] last seed was {last_seed}")
            else:
                print(f"[console] unknown command: {' '.join(cmd)}")
            self.text = ""
        elif ev.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
        else:
            if ev.unicode.isprintable():
                self.text += ev.unicode
        return True

    def draw(self, surf: pygame.Surface) -> None:
        if not self.active:
            return
        surf.blit(self.bg, (PANEL_WIDTH, 0))
        prompt = self.font.render("> " + self.text, True, WHITE)
        surf.blit(prompt, (PANEL_WIDTH + 5, 5))

# ──────────────────────────────────────────────────────────────────
#  main loop sets up ui widgets then runs pygame event render cycle
# ──────────────────────────────────────────────────────────────────
def main() -> None:
    global screen_ref, pending_preset, PATH_COLOUR, FRONTIER_COLOUR, seed_pending

    pygame.init()
    screen_ref = pygame.display.set_mode((TOTAL_W, TOTAL_H))
    pygame.display.set_caption("Maze + visual solver")
    clock = pygame.time.Clock()

    # build gui widgets ----------------------------------------------------
    slider  = Slider(20, 50, 160, 5, 100, DEFAULT_CELLS, "Maze Size")
    solve_b = Button(205, 30, 80, 50, "Solve")
    pause_b = Button(305, 30, 80, 50, "Pause")
    reset_b = Button(405, 30, 80, 50, "Reset")

    alg_labels = ["DFS", "BFS", "Dijkstra", "A*", "Bidirectional", "Jump Point Search"]
    alg_btns: list[Button] = []
    bw, bh, gx, gy = 200, 90, 20, 20
    start_y = 120
    for i, lbl in enumerate(alg_labels):
        r, c = divmod(i, 2)
        alg_btns.append(Button(38 + c * (bw + gx), start_y + r * (bh + gy), bw, bh, lbl))

    last_row_y = start_y + 3.2 * (bh + gy)
    set_btn  = Button(38,             last_row_y + 90, bw, 60, "settings")
    help_btn = Button(38 + bw + gx,   last_row_y + 90, bw, 60, "Help")

    font_small = pygame.font.SysFont("segoe ui", 18)
    created = font_small.render("created by: me", True, WHITE, GREY)
    version = font_small.render("Version: 1.0",  True, WHITE, GREY)

    # console instance
    console = Console()

    # first maze
    reset(screen_ref, DEFAULT_CELLS)
    last_size = slider.get()

    modal: Optional[Modal] = None
    running = True

    # ---------------- main event loop ------------------------------------
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
                continue

            if console.handle_event(ev):
                continue

            if modal:
                if not modal.handle(ev):
                    modal = None
                continue

            slider.handle(ev)

            if solve_b.handle(ev):
                if ui["mode"] == "generation" and ui["fn"] is None:
                    init_solver(ui["algo"], draw_surf, maze["gw"], maze["gh"])
                    ui.update(mode="solution", fn=step_solver)
                    slider.set_locked(True)
                    ui["allow_slider"] = False

            if pause_b.handle(ev):
                ui["running"] = not ui["running"]
                if ui["running"]:
                    ui["next"] = pygame.time.get_ticks() + 30

            if reset_b.handle(ev):
                reset(screen_ref, slider.get())
                slider.set_locked(False)
                last_size = slider.get()

            for b in alg_btns:
                if b.handle(ev):
                    for x in alg_btns:
                        x.active = False
                    b.active = True
                    ui["algo"] = b.text

            if set_btn.handle(ev):
                modal = Modal()

            if help_btn.handle(ev):
                modal = HelpModal()

        # preset requested by modal
        if pending_preset:
            slider.val = pending_preset["size"]
            last_size  = slider.get()
            PATH_COLOUR     = pending_preset["path"]
            FRONTIER_COLOUR = pending_preset["front"]
            seed_pending = pending_preset["seed"]
            seed_control["fixed_seed"] = pending_preset["seed"]
            reset(screen_ref, slider.get())
            slider.set_locked(False)
            pending_preset = None

        # auto reset when slider changed and generator idle
        if slider.get() != last_size and ui.get("allow_slider", False) and not modal:
            last_size = slider.get()
            reset(screen_ref, last_size)

        # advance generator or solver until scheduled catch-up
        if ui.get("running") and ui.get("fn") and not modal:
            now = pygame.time.get_ticks()
            while ui["next"] < now and ui["fn"]:
                if not ui["fn"](draw_surf, maze["gw"], maze["gh"]):
                    ui["fn"] = None
                    break

        # draw static canvas then gui overlay
        screen_ref.blit(draw_surf, (0, 0))
        pygame.draw.rect(screen_ref, GREY, (0, 0, PANEL_WIDTH, TOTAL_H))
        slider.draw(screen_ref)
        solve_b.draw(screen_ref)
        pause_b.draw(screen_ref)
        reset_b.draw(screen_ref)
        for b in alg_btns:
            b.draw(screen_ref)
        set_btn.draw(screen_ref)
        help_btn.draw(screen_ref)
        screen_ref.blit(created, (135, last_row_y + 160))
        screen_ref.blit(version, (135, last_row_y + 185))

        # overlays: modal then console
        if modal:
            modal.draw(screen_ref)
        console.draw(screen_ref)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()

main()
