"""Extension point for external actions (real devices, monitors, staff calls).

Nothing is connected yet, so every external action comes back "not_connected".
To add a device later, pass an object with the same execute() to Assistant;
Model 3 does not change.
"""
from typing import Protocol

from shared.contracts import Action


class DeviceGateway(Protocol):
    def execute(self, action: Action) -> str:
        """Run the action and return its status: "done" or "not_connected"."""
        ...


class NoDevices:
    """The only gateway for now: never touches anything."""

    def execute(self, action: Action) -> str:
        return "not_connected"
