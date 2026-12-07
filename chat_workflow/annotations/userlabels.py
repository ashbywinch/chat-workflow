"""UserLabels: the user-facing label for each field of a model."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from .userlabel import UserLabel

__all__ = ["UserLabels", "user_labels"]


class UserLabels(Mapping[str, "UserLabel"]):
    """The user-facing label for each field of a Pydantic model.

    The map is a domain object: callers read it by field name and iterate the
    pairs, and the build rule lives here rather than in every call site.
    """

    def __init__(self, model: object):
        labels: dict[str, UserLabel] = {}
        model_type = model if isinstance(model, type) else type(model)
        for name, field in getattr(model_type, "model_fields", {}).items():
            for metadata in field.metadata:
                if isinstance(metadata, UserLabel):
                    labels[name] = metadata
                    break
        self._labels: dict[str, UserLabel] = labels

    def __getitem__(self, name: str) -> UserLabel:
        return self._labels[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._labels)

    def __len__(self) -> int:
        return len(self._labels)


def user_labels(model: object) -> UserLabels:
    """Return the label for each field of a Pydantic model."""
    return UserLabels(model)
