"""Read-only dashboard telemetry for the local Genesis process."""
from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

from genesis import __version__


def _system_memory() -> dict[str, int | float | str | None]:
    if os.name == "nt":
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
        used = status.ullTotalPhys - status.ullAvailPhys
        return {
            "status": "available",
            "total_bytes": status.ullTotalPhys,
            "available_bytes": status.ullAvailPhys,
            "used_bytes": used,
            "used_percent": round(used / status.ullTotalPhys * 100, 1),
        }

    if hasattr(os, "sysconf"):
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = page_size * os.sysconf("SC_PHYS_PAGES")
        available = page_size * os.sysconf("SC_AVPHYS_PAGES")
        used = total - available
        return {
            "status": "available",
            "total_bytes": total,
            "available_bytes": available,
            "used_bytes": used,
            "used_percent": round(used / total * 100, 1),
        }

    return {
        "status": "unavailable",
        "total_bytes": None,
        "available_bytes": None,
        "used_bytes": None,
        "used_percent": None,
    }


def _gpu_memory() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {
            "status": "unavailable",
            "reason": "PyTorch não está instalado neste ambiente.",
            "device_name": None,
            "total_bytes": None,
            "used_bytes": None,
            "used_percent": None,
            "utilization_percent": None,
            "utilization_reason": None,
        }

    if not torch.cuda.is_available():
        return {
            "status": "unavailable",
            "reason": "Nenhum dispositivo CUDA disponível.",
            "device_name": None,
            "total_bytes": None,
            "used_bytes": None,
            "used_percent": None,
            "utilization_percent": None,
            "utilization_reason": None,
        }

    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    used_bytes = total_bytes - free_bytes
    try:
        utilization_percent = torch.cuda.utilization(device)
        utilization_reason = None
    except ModuleNotFoundError:
        utilization_percent = None
        utilization_reason = "PyNVML não está instalado neste ambiente."
    return {
        "status": "available",
        "reason": None,
        "device_name": properties.name,
        "total_bytes": total_bytes,
        "used_bytes": used_bytes,
        "used_percent": round(used_bytes / total_bytes * 100, 1),
        "utilization_percent": utilization_percent,
        "utilization_reason": utilization_reason,
    }


def build_dashboard_snapshot(
    conversation_store: Any | None = None,
    model: Any | None = None,
    inference_device: str | None = None,
    moral_model: Any | None = None,
) -> dict[str, Any]:
    conversations = (
        conversation_store.list_conversations()
        if conversation_store is not None
        else None
    )
    replay_buffer = (
        conversation_store.replay_buffer_stats()
        if conversation_store is not None
        else {"items": None, "capacity": None}
    )
    episodic_memory = (
        conversation_store.episodic_memory_stats()
        if conversation_store is not None
        else {"items": None, "bytes": None}
    )
    moral_assessments = (
        conversation_store.moral_assessment_stats()
        if conversation_store is not None
        else {"assessed_memories": None, "feedback_events": None}
    )
    preference_stats = (
        conversation_store.preference_stats()
        if conversation_store is not None
        else {"items": None, "explicit_items": None}
    )
    if conversation_store is None:
        episodic_memory_status = "unavailable"
    elif conversation_store.episodic_memory_enabled:
        episodic_memory_status = "available"
    else:
        episodic_memory_status = "disabled"
    timeline = []
    if conversations:
        timeline = [
            {
                "title": f"Conversa: {conversation['title']}",
                "detail": (
                    f"{conversation['message_count']} "
                    f"{'mensagem' if conversation['message_count'] == 1 else 'mensagens'}"
                ),
                "timestamp": conversation["updated_at"],
            }
            for conversation in reversed(conversations[-5:])
        ]

    parameter_count = model.parameter_count() if model is not None else None
    parameter_target = 5_000_000
    return {
        "updated_at": datetime.now(UTC).isoformat(),
        "project": {"name": "Genesis", "version": __version__},
        "core": {
            "status": "ready" if model is not None else "not_initialized",
            "training_enabled": False,
            "generation_enabled": model is not None,
            "inference_device": inference_device,
            "parameter_count": parameter_count,
            "parameter_target": parameter_target,
            "parameter_delta": (
                parameter_count - parameter_target
                if parameter_count is not None
                else None
            ),
            "architecture_version": (
                "byte_level_decoder" if model is not None else None
            ),
            "layers": model.config.layers if model is not None else None,
            "units": None,
            "connections": None,
        },
        "learning": {
            "status": "not_started",
            "optimization_steps": None,
            "training_loss": None,
            "validation_loss": None,
            "replay_buffer": replay_buffer,
        },
        "resources": {"ram": _system_memory(), "gpu": _gpu_memory()},
        "storage": {
            "checkpoints": {
                "status": "not_configured",
                "count": None,
                "bytes": None,
            }
        },
        "memory": {
            "working": {"status": "not_implemented", "items": None, "bytes": None},
            "episodic": {
                "status": episodic_memory_status,
                **episodic_memory,
            },
            "semantic": {"status": "disabled", "items": None, "bytes": None},
        },
        "moral": {
            "status": "ready" if moral_model is not None else "untrained",
            "assessed_memories": moral_assessments["assessed_memories"],
            "feedback_events": moral_assessments["feedback_events"],
            "independent_model": True,
            "can_delete_memories": False,
        },
        "personality": {
            "status": "recording_only",
            "enabled": False,
            "registered_preferences": preference_stats["items"],
            "explicit_preferences": preference_stats["explicit_items"],
            "topics_enabled": False,
            "random_priors_active": False,
        },
        "activity": {
            "conversations": len(conversations) if conversations is not None else None,
            "moral_decisions": None,
            "preferences": preference_stats["items"],
            "timeline": timeline,
        },
    }
