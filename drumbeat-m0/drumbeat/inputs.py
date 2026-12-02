"""统一输入抽象层。

对应任务：T-B02。

把键鼠 / 手柄 / 触屏映射到同一套动作语义（移动 / 跳 / 攻击 / 抢步 / 下蹲），
并在**按键发生的那一刻**记录音频时钟时间戳——这是按键帧锚点判定的前提。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import pygame

ACTIONS = ("left", "right", "up", "down", "jump", "attack", "dash", "finisher")


@dataclass
class Press:
    action: str
    audio_time: float


@dataclass
class InputFrame:
    held: dict[str, bool] = field(default_factory=dict)
    presses: list[Press] = field(default_factory=list)
    releases: list[str] = field(default_factory=list)

    def just_pressed(self, action: str) -> bool:
        return any(p.action == action for p in self.presses)

    def first_press_time(self, action: str) -> float | None:
        for p in self.presses:
            if p.action == action:
                return p.audio_time
        return None

    def axis_x(self) -> float:
        return (1.0 if self.held.get("right") else 0.0) - (1.0 if self.held.get("left") else 0.0)


_KEYMAP = {
    pygame.K_a: "left", pygame.K_LEFT: "left",
    pygame.K_d: "right", pygame.K_RIGHT: "right",
    pygame.K_w: "up", pygame.K_UP: "up",
    pygame.K_s: "down", pygame.K_DOWN: "down",
    pygame.K_SPACE: "jump", pygame.K_k: "jump",
    pygame.K_j: "attack", pygame.K_l: "dash",
    pygame.K_LSHIFT: "dash", pygame.K_RSHIFT: "dash",
    pygame.K_f: "finisher", pygame.K_e: "finisher",
}

_PAD_BUTTONS = {0: "jump", 1: "dash", 2: "attack", 3: "finisher"}


class InputManager:
    def __init__(self) -> None:
        self.frame = InputFrame()
        # 只有窗口关闭事件会置位；Esc 只负责状态切换，不退出进程。
        self.quit_requested = False
        self.joysticks: list[pygame.joystick.Joystick] = []
        self.last_device = "keyboard"
        # 手势桥接：默认未启用；attach_gesture() 后由 apply_gesture() 注入虚拟输入
        self.gesture_bridge = None
        self.gesture_facing: Callable[[], int] = lambda: 1
        self.gesture_latency_ms = 0.0
        self._gesture_active: dict[str, float] = {}
        self._init_joysticks()

    def _init_joysticks(self) -> None:
        try:
            pygame.joystick.init()
            for i in range(pygame.joystick.get_count()):
                js = pygame.joystick.Joystick(i)
                js.init()
                self.joysticks.append(js)
        except Exception:
            self.joysticks = []

    def refresh_joysticks(self) -> None:
        self.joysticks = []
        self._init_joysticks()

    def poll(self, audio_time: float) -> InputFrame:
        """读取本帧事件并给每个按键打上音频时间戳。"""
        f = InputFrame(held=dict(self.frame.held))
        for event in pygame.event.get():
            self._handle(event, f, audio_time)
        self._poll_joystick_axes(f)
        self.frame = f
        return f

    def _handle(self, event: pygame.event.Event, f: InputFrame, t: float) -> None:
        if event.type == pygame.QUIT:
            self.quit_requested = True
            return
        if event.type == pygame.KEYDOWN:
            action = _KEYMAP.get(event.key)
            if action:
                self.last_device = "keyboard"
                if not f.held.get(action):
                    f.presses.append(Press(action, t))
                f.held[action] = True
        elif event.type == pygame.KEYUP:
            action = _KEYMAP.get(event.key)
            if action:
                f.held[action] = False
                f.releases.append(action)
        elif event.type == pygame.JOYBUTTONDOWN:
            action = _PAD_BUTTONS.get(event.button)
            if action:
                self.last_device = "gamepad"
                if not f.held.get(action):
                    f.presses.append(Press(action, t))
                f.held[action] = True
        elif event.type == pygame.JOYBUTTONUP:
            action = _PAD_BUTTONS.get(event.button)
            if action:
                f.held[action] = False
                f.releases.append(action)
        elif event.type == pygame.JOYHATMOTION:
            self.last_device = "gamepad"
            x, y = event.value
            self._set_axis(f, "left", x < 0, t)
            self._set_axis(f, "right", x > 0, t)
            self._set_axis(f, "down", y < 0, t)
            self._set_axis(f, "up", y > 0, t)
        elif event.type == pygame.JOYDEVICEADDED:
            self.refresh_joysticks()

    def _set_axis(self, f: InputFrame, action: str, active: bool, t: float) -> None:
        if active and not f.held.get(action):
            f.presses.append(Press(action, t))
        f.held[action] = active

    def _poll_joystick_axes(self, f: InputFrame) -> None:
        if not self.joysticks:
            return
        try:
            ax = self.joysticks[0].get_axis(0)
        except Exception:
            return
        dead = 0.35
        if abs(ax) > dead:
            self._set_axis(f, "left", ax < 0, self.frame_audio_time)
            self._set_axis(f, "right", ax > 0, self.frame_audio_time)

    @property
    def frame_audio_time(self) -> float:
        return getattr(self, "_frame_t", 0.0)

    def set_frame_time(self, t: float) -> None:
        self._frame_t = t

    # ------------------------------------------------------------------ 手势虚拟输入
    # 敲左/右鼓面（含转向连击）同时算一次游戏攻击判定。
    # 方向键负责走位，attack 负责进入 judgement.judge()，两者共用同一时间戳。
    TAP_GESTURES = frozenset({"left", "right", "turn_left", "turn_right"})

    def attach_gesture(self, bridge, facing_provider: Callable[[], int] | None = None,
                       latency_ms: float | None = None) -> None:
        """挂接 GestureBridge。facing_provider 返回 1 / -1，用于「前进」方向。"""
        self.gesture_bridge = bridge
        if facing_provider is not None:
            self.gesture_facing = facing_provider
        if latency_ms is None:
            latency_ms = float(getattr(bridge, "latency_ms", 0.0))
        self.gesture_latency_ms = float(latency_ms)

    def apply_gesture(self, frame: InputFrame, audio_time: float) -> InputFrame:
        """把本帧收到的手势事件转成虚拟按键，写回 frame 与 self.frame。"""
        bridge = self.gesture_bridge
        if bridge is None:
            return frame
        now = time.monotonic()
        tap_injected = False  # 同一帧左右双敲只结算一次攻击判定
        for ev in bridge.drain():
            action, duration = bridge.ACTION_MAP.get(ev.action, (None, 0.0))
            if action is None:
                # forward：沿当前面向持续前进
                action = "left" if self.gesture_facing() < 0 else "right"
                duration = float(ev.params.get("hold_ms", 1200)) / 1000.0
            press_time = max(0.0, float(audio_time) - self.gesture_latency_ms / 1000.0)
            if not frame.held.get(action):
                frame.presses.append(Press(action, press_time))
            frame.held[action] = True
            self._gesture_active[action] = now + duration
            self.last_device = "gesture"
            # 左右鼓面敲击 = 走位 + 攻击判定，时间戳与走位一致
            if (ev.action in self.TAP_GESTURES and not tap_injected
                    and not frame.held.get("attack")):
                frame.presses.append(Press("attack", press_time))
                self._gesture_active["attack"] = now + 0.06
                tap_injected = True

        for action, until in list(self._gesture_active.items()):
            if until <= now:
                self._gesture_active.pop(action, None)
                if not any(p.action == action for p in frame.presses):
                    frame.held[action] = False
                    frame.releases.append(action)
            else:
                frame.held[action] = True
        self.frame = frame
        return frame