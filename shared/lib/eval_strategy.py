"""LeRobot rollout strategy behind run_eval.py: many scored, recorded trials with the model loaded once.

Uses LeRobot's episodic trial loop, with three differences: the next trial starts only when you press
Enter (LeRobot's starts by itself when the reset time runs out), every trial gets a score and a note,
and keys are read only from this terminal. LeRobot listens to the whole desktop on X11, so typing a
note in an editor could start or end a trial.
"""

from __future__ import annotations

import logging
import select
import sys
import termios
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from common import ConfigError
from evaluation_file import EvaluationWriter
from lerobot.datasets import VideoEncodingManager
from lerobot.rollout.configs import RolloutStrategyConfig
from lerobot.rollout.strategies.episodic import EpisodicStrategy
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.keyboard_input import TerminalKeyListener

logger = logging.getLogger("so101")


class EndSession(Exception):
    """The operator ended the session (q, Esc or Ctrl-C)."""


@RolloutStrategyConfig.register_subclass("so101_eval")
@dataclass
class EvalStrategyConfig(RolloutStrategyConfig):
    dataset_mode: ClassVar[str] = "required"

    writer: Any = None  # EvaluationWriter
    log_file: Any = None  # Path


class EvalStrategy(EpisodicStrategy):
    def setup(self, ctx) -> None:
        self._init_engine(ctx)
        log_file: Path = self.config.log_file
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_file)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logging.getLogger().addHandler(handler)

    def run(self, ctx) -> None:
        dataset = self._require_dataset(ctx.data)
        writer: EvaluationWriter = self.config.writer
        timer = CycleTimer(ctx.runtime.cfg.fps, self._require_interpolator().multiplier)
        with VideoEncodingManager(dataset):
            try:
                while True:
                    self._trial(ctx, dataset, writer, timer)
            except EndSession:
                logger.info("Session ended: %d trials saved", writer.trials)
            finally:
                if dataset.has_pending_frames():  # a trial that was never scored
                    dataset.clear_episode_buffer()
                timer.log_run_summary()

    def _trial(self, ctx, dataset, writer: EvaluationWriter, timer: CycleTimer) -> None:
        number = writer.trials + 1
        bar = "█" * 64
        self._ask(
            ctx,
            f"\n{bar}\n\n    READY for trial {number}: set up the desk, then clear the arm's space\n\n"
            f"{bar}\n\nEnter: start   q: finish > ",
            live_view=True,
        )

        events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}

        def on_key(key: str) -> None:
            if key not in ("right", "left", "esc"):
                return
            events["rerecord_episode"] = key == "left"
            events["stop_recording"] = key == "esc"
            events["exit_early"] = True

        logger.info("Trial %d started", number)
        print("\n    → end the trial   ← discard it   Esc discard it and finish\n", flush=True)
        self._start_episode(ctx.hardware.robot_wrapper, timer)
        keys = TerminalKeyListener(on_key)
        keys.start()
        try:
            self._policy_loop(
                ctx=ctx,
                robot=ctx.hardware.robot_wrapper,
                events=events,
                features=ctx.data.dataset_features,
                timer=timer,
                control_time_s=ctx.runtime.cfg.duration,
                dataset=dataset,
            )
        finally:
            keys.stop()
        logger.info("Trial %d stopped", number)
        timer.log_episode_summary(f"trial {number}")

        if events["stop_recording"] or ctx.runtime.shutdown_event.is_set():
            raise EndSession  # teardown moves the arm back
        if not self.return_to_initial_position(ctx.hardware):
            logger.error("The arm could not go back to its starting pose: ending the session")
            raise EndSession
        if events["rerecord_episode"]:
            dataset.clear_episode_buffer()
            logger.info("Trial %d discarded", number)
            return

        score = self._ask_score(ctx, number, writer.scores)
        if score is None:
            dataset.clear_episode_buffer()
            logger.info("Trial %d discarded", number)
            return
        notes = self._ask(ctx, "Note (optional, you can add more in the file): ", quit_key=False)
        print("Saving the video…", flush=True)
        dataset.save_episode()
        while True:
            try:
                writer.add_trial(dataset.num_episodes - 1, score, notes)
                break
            except ConfigError as e:
                self._ask(
                    ctx, f"\n{e}\nFix the file, then press Enter to try again: ", quit_key=False
                )
        logger.info("Trial %d: %s. %s", number, score, notes)

    def _ask_score(self, ctx, number: int, scores: list[str]) -> str | None:
        options = "   ".join(f"{i} {score}" for i, score in enumerate(scores, 1))
        while True:
            answer = self._ask(
                ctx, f"\nTrial {number} score:   {options}   d discard > ", quit_key=False
            )
            if answer == "d":
                return None
            if answer in scores:
                return answer
            if answer.isdecimal() and 1 <= int(answer) <= len(scores):
                return scores[int(answer) - 1]
            print(f"Type a number from 1 to {len(scores)}, or d.")

    def _ask(self, ctx, prompt: str, *, live_view: bool = False, quit_key: bool = True) -> str:
        """Read one line from this terminal. Ctrl-C ends the session (LeRobot turns it into an event,
        so a plain input() would ignore it). Keys pressed before the question don't count."""
        update: Callable[[], None] = (
            (lambda: self._show_cameras(ctx))
            if live_view and ctx.runtime.cfg.display_data
            else lambda: None
        )
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        print(prompt, end="", flush=True)
        while not select.select([sys.stdin], [], [], 0.1)[0]:
            if ctx.runtime.shutdown_event.is_set():
                raise EndSession
            update()
        line = sys.stdin.readline()
        if not line or (quit_key and line.strip().lower() == "q"):  # "" = the terminal is gone
            raise EndSession
        return line.strip()

    def _show_cameras(self, ctx) -> None:
        obs = ctx.hardware.robot_wrapper.get_observation()
        self._log_telemetry(ctx.processors.robot_observation_processor(obs), None, ctx.runtime)
