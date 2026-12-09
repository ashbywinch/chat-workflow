import inspect
import typing
from collections.abc import Callable
from typing import Any, TypeVar, cast

from pydantic import BaseModel

__all__ = ["resolve_return_type"]


class ReturnTypeResolver:
    """Resolve the actual return type of a decorated function.

    Handles Self, TypeVar, and concrete BaseModel return types. The function,
    the decorated call and its arguments are the state every step reads.
    """

    def __init__(
        self,
        raw_func: Callable[..., Any],
        func: Callable[..., Any],
        args: tuple[Any, ...],
        # lucidlint: ignore record-shape the call-time kwargs are arbitrary per decorated function
        kwargs: dict[str, Any],
    ) -> None:
        self.raw_func: Callable[..., Any] = raw_func
        self.func: Callable[..., Any] = func
        self.args: tuple[Any, ...] = args
        self.kwargs: dict[str, Any] = kwargs

    @staticmethod
    def _bare(annotation: Any) -> Any:
        if typing.get_origin(annotation) is typing.Annotated:
            return typing.get_args(annotation)[0]
        return annotation

    def resolve(self) -> Any | None:
        """The return type, with Self and TypeVar replaced by the real type."""
        return_type = typing.get_type_hints(self.raw_func, include_extras=True).get("return")
        if return_type is typing.Self:
            return self._self()
        if isinstance(return_type, TypeVar):
            return self._generic(return_type)
        return return_type

    def _generic(self, return_type: TypeVar) -> type[BaseModel]:
        bound_type = return_type.__bound__
        if bound_type is None or not issubclass(bound_type, BaseModel):
            raise TypeError(
                f"Leaf function '{self.func.__name__}' TypeVar bound must be a Pydantic model, bound is {bound_type}"
            )
        actual_return_type: type[BaseModel] = cast(type[BaseModel], return_type)
        param_hints = typing.get_type_hints(self.raw_func, include_extras=True)
        typevar_params = [
            name
            for name, annotation in param_hints.items()
            if name != "return" and self._bare(annotation) is return_type
        ]
        for param_name in typevar_params:
            if param_name in self.kwargs:
                actual_return_type = type(self.kwargs[param_name])
                break
            sig = inspect.signature(self.raw_func)
            param_names = list(sig.parameters.keys())
            if param_name in param_names:
                idx = param_names.index(param_name)
                if idx < len(self.args):
                    actual_return_type = type(self.args[idx])
                    break
        return actual_return_type

    def _self(self) -> Any:
        qualname = self.raw_func.__qualname__
        parts = qualname.rsplit(".", 1)
        if len(parts) < 2:
            raise TypeError(
                f"Leaf function '{self.func.__name__}' uses Self return type but is not a method on a class"
            )
        class_name = parts[0]
        return self.raw_func.__globals__.get(class_name)


def resolve_return_type(
    raw_func: Callable[..., Any],
    func: Callable[..., Any],
    args: tuple[Any, ...],
    # lucidlint: ignore record-shape the call-time kwargs are arbitrary per decorated function
    kwargs: dict[str, Any],
) -> Any | None:
    """Resolve the actual return type of a function (module entry point)."""
    return ReturnTypeResolver(raw_func, func, args, kwargs).resolve()
