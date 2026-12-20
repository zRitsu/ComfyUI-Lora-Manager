"""Resolve model sampling presets for fixed or dynamically selected models."""

from __future__ import annotations

import logging
from typing import Any, Optional

from ..services.sampling_preset_service import SamplingPresetService
from ..utils.sampling_presets import format_trigger_words
from ..utils.utils import get_checkpoint_info_absolute, model_patcher_to_name
from .checkpoint_loader import CheckpointLoaderLM


logger = logging.getLogger(__name__)


class ModelSamplingPresetLM:
    NAME = "Model Sampling Preset (LoraManager)"
    CATEGORY = "Lora Manager/utils"
    _last_mirrored: dict[str, tuple[str, str, str, str]] = {}
    DESCRIPTION = (
        "Resolve steps, CFG, sampler, scheduler, and positive/negative trigger "
        "words for a checkpoint or diffusion model. Recommended and Custom are "
        "resolved again from the actual MODEL at execution and mirrored back to "
        "the widgets. Manual uses the current widget values without reading or "
        "writing presets."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        import comfy.samplers  # pyright: ignore[reportMissingImports]

        return {
            "required": {
                "model": ("MODEL",),
                "preset": (
                    ["recommended", "custom", "manual"],
                    {
                        "default": "recommended",
                        "tooltip": (
                            "Recommended and Custom are resolved for the actual model "
                            "at execution. Manual uses the current widget values."
                        ),
                    },
                ),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 7.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "round": 0.01,
                    },
                ),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "normal"}),
            },
            "optional": {
                "positive_trigger_words": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Positive trigger words...",
                        "tooltip": (
                            "Positive trigger words resolved from the model's sampling "
                            "preset, or manually entered in Manual mode."
                        ),
                    },
                ),
                "negative_trigger_words": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Negative trigger words...",
                        "tooltip": (
                            "Negative trigger words or prompt resolved from the model's "
                            "sampling preset, or manually entered in Manual mode."
                        ),
                    },
                ),
            },
            "hidden": {"id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("INT", "FLOAT", "*", "*", "STRING", "STRING")
    RETURN_NAMES = (
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "positive_trigger_words",
        "negative_trigger_words",
    )
    OUTPUT_TOOLTIPS = (
        "Sampling steps for the current run.",
        "CFG scale for the current run.",
        "Sampler name for the current run.",
        "Scheduler for the current run.",
        "Positive trigger words for the current run.",
        "Negative trigger words for the current run.",
    )
    FUNCTION = "get_sampling_params"

    @classmethod
    def IS_CHANGED(
        cls,
        preset: str,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive_trigger_words: str = "",
        negative_trigger_words: str = "",
        **kwargs: Any,
    ) -> Any:
        if preset in ("recommended", "custom"):
            return float("NaN")
        return (
            steps,
            float(cfg),
            sampler_name,
            scheduler,
            positive_trigger_words,
            negative_trigger_words,
        )

    @staticmethod
    def _send_update(
        node_id: Optional[str],
        *,
        preset: str,
        model_name: str,
        file_path: str,
        values: dict[str, Any],
        warnings: list[str],
        trigger_word_groups: Optional[list[str]] = None,
        negative_trigger_word_groups: Optional[list[str]] = None,
    ) -> None:
        try:
            from server import PromptServer  # pyright: ignore[reportMissingImports]

            payload: dict[str, Any] = {
                "id": node_id,
                "preset": preset,
                "model_name": model_name,
                "file_path": file_path,
                "values": values,
                "warnings": warnings,
            }
            if trigger_word_groups is not None:
                payload["trigger_word_groups"] = trigger_word_groups
            if negative_trigger_word_groups is not None:
                payload["negative_trigger_word_groups"] = negative_trigger_word_groups

            PromptServer.instance.send_sync("lm_model_sampling_preset", payload)
        except Exception as exc:
            logger.debug("Unable to mirror sampling preset values to the UI: %s", exc)

    @staticmethod
    def _installed_value(
        value: Any, fallback: Any, options: Any, label: str
    ) -> tuple[Any, str]:
        """Pick a value that exists in this install, preferring the widget one.

        A missing name whose last path segment is installed is a category alias
        (RES4LYF exposes ``multistep/res_3m`` while its native registration is
        ``res_3m``), so resolve it before falling back to the widget value.
        """

        installed = list(options or ())
        if value in installed:
            return value, ""
        alias = (
            value.rsplit("/", 1)[-1]
            if isinstance(value, str) and "/" in value
            else ""
        )
        if alias and alias in installed:
            return (
                alias,
                f"{label} '{value}' is not installed; using '{alias}' (category alias)",
            )
        if fallback in installed:
            return fallback, f"{label} '{value}' is not installed; using '{fallback}'"
        replacement = installed[0] if installed else fallback
        return replacement, f"{label} '{value}' is not installed; using '{replacement}'"

    def get_sampling_params(
        self,
        model: Any,
        preset: str,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive_trigger_words: str = "",
        negative_trigger_words: str = "",
        id: Optional[str] = None,
    ) -> tuple[int, float, str, str, str, str]:
        fallback = {
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler": sampler_name,
            "scheduler": scheduler,
            "positive_trigger_words": positive_trigger_words or "",
            "negative_trigger_words": negative_trigger_words or "",
        }
        if preset == "manual":
            return (
                steps,
                float(cfg),
                sampler_name,
                scheduler,
                fallback["positive_trigger_words"],
                fallback["negative_trigger_words"],
            )
        if preset not in ("recommended", "custom"):
            raise ValueError(f"Unknown sampling preset: {preset}")

        values = dict(fallback)
        warnings = []
        model_name = model_patcher_to_name(model) or ""
        file_path = ""
        selected: dict[str, Any] = {}
        preset_resolved = False
        resolved_positive_groups: Optional[list[str]] = None
        resolved_negative_groups: Optional[list[str]] = None
        prior = self._last_mirrored.get(str(id)) if id is not None else None
        if not model_name:
            warnings.append("Could not recover the source model; using widget values")
        else:
            candidate_path, metadata = get_checkpoint_info_absolute(model_name)
            if metadata is None:
                warnings.append(
                    f"Model '{model_name}' is not indexed; using widget values"
                )
            else:
                file_path = candidate_path
                try:
                    response = CheckpointLoaderLM._run_async(
                        lambda: SamplingPresetService.get_presets_for_file(
                            file_path,
                            name=model_name,
                            sub_type=metadata.get("sub_type", "checkpoint"),
                        )
                    )
                    if preset == "custom":
                        selected = response.get("custom") or {}
                        if not selected:
                            warnings.append("No custom preset; using widget values")
                        else:
                            preset_resolved = True
                    else:
                        selected = response.get("recommended", {}).get("values") or {}
                        preset_resolved = True
                        if not selected:
                            warnings.append(
                                "No example-image sampling metadata; using widget values"
                            )
                except Exception as exc:
                    logger.warning("Failed to resolve sampling preset for %s: %s", model_name, exc)
                    warnings.append(f"Preset lookup failed: {exc}")

        for field in ("steps", "cfg", "sampler", "scheduler"):
            if selected.get(field) is not None:
                values[field] = selected[field]
        if preset_resolved:
            trigger_map = (
                ("trigger_words", "positive_trigger_words"),
                ("negative_trigger_words", "negative_trigger_words"),
            )
            for preset_key, widget_key in trigger_map:
                if selected.get(preset_key) is not None:
                    groups: Optional[list[str]] = list(selected[preset_key])
                    values[widget_key] = format_trigger_words(groups)
                else:
                    prior_value = (
                        prior[2]
                        if widget_key == "positive_trigger_words"
                        else prior[3]
                    ) if prior is not None else None
                    if (
                        prior is not None
                        and (prior[0], prior[1]) != (file_path, preset)
                        and fallback[widget_key] == prior_value
                    ):
                        values[widget_key] = ""
                        groups = []
                    else:
                        values[widget_key] = fallback[widget_key]
                        groups = None
                if widget_key == "positive_trigger_words":
                    resolved_positive_groups = groups
                else:
                    resolved_negative_groups = groups

        import comfy.samplers  # pyright: ignore[reportMissingImports]

        samplers = list(getattr(comfy.samplers.KSampler, "SAMPLERS", ()))
        schedulers = list(getattr(comfy.samplers.KSampler, "SCHEDULERS", ()))
        values["sampler"], sampler_note = self._installed_value(
            values["sampler"], fallback["sampler"], samplers, "Sampler"
        )
        if sampler_note:
            warnings.append(sampler_note)
        values["scheduler"], scheduler_note = self._installed_value(
            values["scheduler"], fallback["scheduler"], schedulers, "Scheduler"
        )
        if scheduler_note:
            warnings.append(scheduler_note)

        output = (
            int(values["steps"]),
            float(values["cfg"]),
            values["sampler"],
            values["scheduler"],
            values["positive_trigger_words"],
            values["negative_trigger_words"],
        )
        if id is not None and file_path:
            self._last_mirrored[str(id)] = (file_path, preset, output[4], output[5])
        self._send_update(
            id,
            preset=preset,
            model_name=model_name,
            file_path=file_path,
            values={
                "steps": output[0],
                "cfg": output[1],
                "sampler_name": output[2],
                "scheduler": output[3],
                "positive_trigger_words": output[4],
                "negative_trigger_words": output[5],
            },
            warnings=warnings,
            trigger_word_groups=resolved_positive_groups,
            negative_trigger_word_groups=resolved_negative_groups,
        )
        return output
