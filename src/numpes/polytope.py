"""Module for polytope and zonotope functionalities

Classes
-------
Polytope
    A class representing a convex polytope defined by either linear (in)equalities
    or as the convex hull of a set of vertices and corresponding rays.

Functions
---------
poly
    A factory function for creating Polytope instances.
poly_from_verts
    A factory function for creating a Polytope instance from vertices and rays.
poly_from_ineq
    A factory function for creating a Polytope instance from linear (in)equalities.
poly_from_bounds
    A factory function for creating a Polytope instance from upper and lower bounds.
"""

from __future__ import annotations

from copy import copy
from itertools import product as iterproduct
from math import factorial
from types import EllipsisType
from typing import TYPE_CHECKING, cast, overload

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch
except ImportError:
    pass

from numpes._config import CFG, algo_options
from numpes._internal.common import get_axes_color
from numpes._internal.multipledispatch import multipledispatch
from numpes._internal.printing import format_as_set, format_spec_to_opts, pad, repr_items
from numpes.exceptions import ConversionError, DimensionError, InvalidCombinationOfArgumentsError, InvalidOperationError, InvalidRepresentationError
from numpes.subspace import Subspace
from numpes.utils.linalg import find_implicit, is_sing, is_square, minimize_hrepr, minimize_vrepr
from numpes.utils.linprog import Status, solve_lp
from numpes.utils.misc import as_list
from numpes.utils.plot import plot_bounded_facet_3d, plot_bounded_poly_2d, plot_line
from numpes.utils.spatial import conv, enum_facets, enum_gens

if TYPE_CHECKING:
    from typing import Any, Literal, Optional, Self, Sequence

    from matplotlib.axes import Axes  # FIXME: Should we make this a lazy import/exclude import error if matplotlib is not installed?
    from matplotlib.typing import ColorType
    from mpl_toolkits.mplot3d import Axes3D  # type: ignore[import-untyped]
    from numpy.typing import ArrayLike, NDArray

    from numpes._internal.axes import Axes1D


# TODO: Inherit from a common base class ConvexRegion
class Polytope:
    """Polytope represented in either V-representation (vertices) or H-representation (half-spaces).

    A polytope is the convex hull of a finite set of points in R^n (V-representation) or the bounded intersection
    of a finite number of half-spaces (H-representation). This class provides methods to convert between these
    representations and perform operations on polytopes.

    Attributes
    ----------
    A : NDArray[('m', 'n'), float]
        The matrix of shape (m, n) defining the m half-spaces in H-representation (Ax <= b).
    b : NDArray[('m',), float]
        The vector of shape (m,) defining the m half-spaces in H-representation (Ax <= b).
    verts: NDArray[('k', 'n'), float]
        The matrix of shape (k, n) defining the k vertices in V-representation.

    Methods
    -------
    mink_sum
        Compute the Minkowski sum of this polytope with another polytope.
    """

    # TODO: Replace `ArrayLike` with `ArrayLike[float | int]`
    # pylint: disable=unused-argument
    @multipledispatch
    def __init__(self,
                 *args: Any,
                 n: Optional[int] = None,
                 verts: Optional[ArrayLike] = None,
                 rays: Optional[ArrayLike] = None,
                 A: Optional[ArrayLike] = None,
                 b: Optional[ArrayLike] = None,
                 A_eq: Optional[ArrayLike] = None,
                 b_eq: Optional[ArrayLike] = None,
                 ) -> None:
        """Initialize a polytope from vertices, half-spaces, or dimension. See `pes.poly` for further documentation.

        This is a fallback method linked to multiple dispatch when no suitable methods are found.

        Raises
        ------
        InvalidCombinationOfArgumentsError
            If no positional or keywords arguments are provided
        """
        self._vrepr: tuple[NDArray, NDArray] | None = None
        self._hrepr: tuple[NDArray, NDArray] | None = None
        self._is_empty: bool | None = None
        self._is_degen: bool | None = None  # FIXME: This should just be an inferred property from _is_full_dim and _is_bounded, right?
        self._is_bounded: bool | None = None
        self._is_full_dim: bool | None = None
        self._is_pointed: bool | None = None
        self._is_singleton: bool | None = None
        self._dim: int | None = None
        self._vol: float | None = None
        self._diam: float | None = None
        self._width: float | None = None  # FIXME: We should create a method `width`, and call this`min_width`
        self._chebcr: tuple[NDArray, float] | None = None

        # NOTE: This is the fallback method if no dispatchers match, and should raise an error
        kwargs = {key: value for key, value in {
            'n': n,
            'verts': verts,
            'rays': rays,
            'A': A,
            'b': b,
            'A_eq': A_eq,
            'b_eq': b_eq,
        }.items() if value is not None}

        if len(args) == 0 and 'n' in kwargs:
            if 'rays' in kwargs:
                raise InvalidCombinationOfArgumentsError("Cannot provide 'rays' when initializing an empty polytope")
            if 'A_eq' in kwargs or 'b_eq' in kwargs:
                raise InvalidCombinationOfArgumentsError("Cannot provide 'A_eq' or 'b_eq' "
                                                         "when initializing an empty polytope")
        if len(args) == 0 and 'verts' in kwargs:
            if 'n' in kwargs:
                raise InvalidCombinationOfArgumentsError("Cannot provide 'n' when initializing from vertices")
        if len(args) != 0 or len(kwargs) != 0:
            raise InvalidCombinationOfArgumentsError("An invalid number or combination of arguments "
                                                     f"was provided, received args={args}, kwargs={kwargs}. "
                                                     "Please refer to the documentation for details on valid "
                                                     "combinations or arguments.")

    @__init__.register(len_args=0, len_kwargs='!=0', exclude_kwargs=['verts', 'rays', 'A', 'b', 'A_eq', 'b_eq'])
    def _init_empty(self,
                    *,
                    n: int,
                    ) -> None:
        """Initialize an empty polytope in R^n. Requires the keyword argument `n` for the ambient dimension.

        Parameters
        ----------
        n : int
            Dimension of the ambient space.

        Raises
        ------
        TypeError
            If `n` is not an integer
        ValueError
            If n is integer, but not strictly positive
        """
        if not isinstance(n, int):
            raise TypeError(f"Dimension 'n' must be a positive integer, received {n} of type '{type(n).__name__}'")
        if n <= 0:
            raise ValueError(f"Dimension 'n' must be a positive integer, got n={n}")
        self._vrepr = (np.empty((0, n)), np.empty((0, n)))
        self._hrepr = (np.array([[0] * n + [-1]]), np.empty((0, n + 1)))
        self._is_empty = True
        self._is_degen = True
        self._is_bounded = True
        self._is_full_dim = False
        self._is_pointed = True
        self._is_singleton = False
        self._dim = 0
        self._vol = 0
        self._diam = np.nan
        self._width = 0
        self._chebcr = (np.full(n, np.nan), np.nan)

    @__init__.register(len_args=1)
    @__init__.register(len_args=0, include_kwargs=['verts'])
    def _init_vrepr(self,
                    *args: ArrayLike,
                    **kwargs: ArrayLike,
                    ) -> None:
        """Initialize a polytope from vertices (V-representation).

        Parameters
        ----------
        verts : NDArray[("k", "n"), float]
            A matrix of shape (k, n) representing k vertices in R^n (V-representation).
        rays : NDArray[("k", "n"), float], optional
            Rays for unbounded polytopes.

        Raises
        ------
        InvalidCombinationOfArguments
            If the required keyword argument `verts` is missing or if the provided arguments are inconsistent.
        """
        known_kwargs = {
            'verts',
            'rays',
            'n',
            'A',
            'b',
            'A_eq',
            'b_eq'
        }
        unknown_kwargs = {k: v for k, v in kwargs.items() if k not in known_kwargs}
        if unknown_kwargs:
            raise InvalidCombinationOfArgumentsError("An invalid number or combination of arguments was provided, "
                                                     f"received args={args}, kwargs={dict(kwargs)}. Please refer "
                                                     "to the documentation for details on valid "
                                                     "combinations or arguments.")
        if 'A' in kwargs or 'b' in kwargs:
            raise InvalidCombinationOfArgumentsError("Cannot provide 'A' or 'b' when initializing from vertices")
        if 'A_eq' in kwargs or 'b_eq' in kwargs:
            raise InvalidCombinationOfArgumentsError("Cannot provide 'A_eq' or 'b_eq' when initializing from vertices")
        if len(args) == 1:
            if isinstance(*args, int) and 'n' not in kwargs:
                raise TypeError("A single positional argument cannot be an integer (for an empty polytope "
                                "initialization). Please refer to the documentation for valid argument "
                                "combinations.")
            (verts,) = args
        else:
            verts = kwargs['verts']
        if verts is None:
            if 'rays' in kwargs:
                if 'n' in kwargs:
                    raise InvalidCombinationOfArgumentsError("Cannot provide 'n' when providing rays")
                rays = kwargs['rays']
                rays = np.atleast_2d(rays)
                verts = np.empty((0, rays.shape[1]))
            elif 'n' in kwargs:
                n = kwargs['n']
                if not isinstance(n, int):
                    raise TypeError(f"Dimension 'n' must be a positive integer, received {n} of type '{type(n).__name__}'")
                if n <= 0:
                    raise ValueError(f"Dimension 'n' must be a positive integer, got n={n}")
                verts = np.empty((0, n))
            else:
                raise InvalidCombinationOfArgumentsError("If 'verts' is None, either 'rays' or 'n' must be provided as a keyword argument")
        else:
            if 'n' in kwargs:
                raise InvalidCombinationOfArgumentsError("Cannot provide 'n' when initializing from vertices")
        verts = np.atleast_2d(verts)
        if verts.ndim != 2:
            raise ValueError("Vertices must be provided as a 2D array of shape (k, n),"
                             f" but received an array of shape {verts.shape}")
        if np.isnan(verts).any():
            raise ValueError("Vertices 'verts' cannot contain NaN values")
        if 'rays' in kwargs:
            rays = kwargs['rays']
            rays = np.atleast_2d(rays)
            if rays.ndim != 2 or rays.shape[1] != verts.shape[1]:
                raise ValueError(f"Rays must be provided as a 2D array of shape (k_rays, "
                                 f"n={verts.shape[1]}), but received an array of shape {rays.shape}")
            if np.isnan(rays).any():
                raise ValueError("Rays 'rays' cannot contain NaN values")
        else:
            rays = np.empty((0, verts.shape[1]))

        self.vrepr = (verts, rays)
        self._hrepr = None
        self._is_empty = None
        self._is_degen = None
        self._is_bounded = None
        self._is_full_dim = None
        self._is_pointed = None
        self._is_singleton = None
        self._dim = None
        self._vol = None
        self._diam = None
        self._width = None
        self._chebcr = None

    @__init__.register(len_args=2)
    @__init__.register(len_args=0, include_kwargs=['A', 'b'])
    def _init_hrepr(self,
                    *args: ArrayLike,
                    **kwargs: ArrayLike,
                    ) -> None:
        """Initialize a polytope from half-spaces (H-representation).

        Parameters
        ----------
        A : NDArray[("m", "n"), float]
            A matrix of shape (m, n) representing m half-spaces in R^n (H-representation).
        b : NDArray[("m",), float]
            A vector of shape (m,) representing m half-spaces in R^n (H-representation).
        A_eq : NDArray[("m_eq", "n"), float], optional
            Matrix of shape (m_eq, n) defining m_eq equality constraints in H-representation (Ax = b).
        b_eq : NDArray[("m_eq",), float], optional
            Vector of shape (m_eq,) defining m_eqp equality constraints in H-representation (Ax = b).

        Raises
        ------
        InvalidCombinationOfArguments
            If the required keyword arguments `A` and `b` are missing or if the provided arguments are inconsistent.
        """
        known_kwargs = {
            'verts',
            'rays',
            'n',
            'A',
            'b',
            'A_eq',
            'b_eq'
        }
        unknown_kwargs = {k: v for k, v in kwargs.items() if k not in known_kwargs}
        if unknown_kwargs:
            raise InvalidCombinationOfArgumentsError("An invalid number or combination of arguments was provided,"
                                                     f" received args={args}, kwargs={dict(kwargs)}. Please refer " "to the documentation for details on valid "
                                                     "combinations or arguments.")
        if 'verts' in kwargs:
            raise InvalidCombinationOfArgumentsError("Cannot provide 'verts' when initializing from half-spaces")
        if 'rays' in kwargs:
            raise InvalidCombinationOfArgumentsError("Cannot provide 'rays' when initializing from half-spaces")
        if len(args) == 2:
            A, b = args
        else:
            A, b = kwargs['A'], kwargs['b']
        if A is None or b is None:
            if b is not None or A is not None:
                raise ValueError(f"If either 'A' or 'b' is provided as None, both must be None, received A={A}, b={b}")
            if 'A_eq' in kwargs or 'b_eq' in kwargs:
                if 'b_eq' not in kwargs or 'A_eq' not in kwargs:
                    raise InvalidCombinationOfArgumentsError("If either 'A_eq' or 'b_eq' is provided, both must be provided")
                if 'n' in kwargs:
                    raise InvalidCombinationOfArgumentsError("Cannot provide 'n' when 'A_eq' or 'b_eq' are provided")
                A_eq = kwargs['A_eq']
                A_eq = np.atleast_2d(A_eq)
                A, b = np.empty((0, A_eq.shape[1])), np.empty((0,))
            elif 'n' in kwargs:
                n = kwargs['n']
                A, b = np.empty((0, n)), np.empty((0,))
        A, b = np.atleast_2d(A), np.atleast_1d(b)
        if A.ndim != 2 or b.ndim != 1 or A.shape[0] != b.size:
            raise ValueError(f"A must be a matrix of size (m, n) and b must be a vector of size (m,),"
                             f" but received A={A.shape}, b={b.shape}.")
        if np.isnan(A).any() or np.isnan(b).any():
            raise ValueError("Inequality matrices 'A' and 'b' cannot contain NaN values")
        if 'A_eq' in kwargs or 'b_eq' in kwargs:
            if 'b_eq' not in kwargs or 'A_eq' not in kwargs:
                raise InvalidCombinationOfArgumentsError("If either 'A_eq' or 'b_eq' is provided, both must be provided")
            A_eq, b_eq = kwargs['A_eq'], kwargs['b_eq']
            A_eq, b_eq = np.atleast_2d(A_eq), np.atleast_1d(b_eq)
            if A_eq.ndim != 2 or b_eq.ndim != 1 or A_eq.shape[0] != b_eq.size or A_eq.shape[1] != A.shape[1]:
                raise ValueError(f"A_eq must be a matrix of shape (m_eq, n={A.shape[1]}) and b_eq must be a vector "
                                 f"of size (m_eq,), but received shape A_eq={A_eq.shape}, b_eq={b_eq.shape}.")
            if np.isnan(A_eq).any() or np.isnan(b_eq).any():
                raise ValueError("Equality matrices 'A_eq' and 'b_eq' cannot contain NaN values")
        else:
            A_eq, b_eq = np.empty((0, A.shape[1])), np.empty((0,))

        self._vrepr = None
        self.hrepr = (np.column_stack((A, b)), np.column_stack((A_eq, b_eq)))
        self._is_empty = None
        self._is_degen = None
        self._is_bounded = None
        self._is_full_dim = None
        self._is_pointed = None
        self._is_singleton = None
        self._dim = None
        self._vol = None
        self._diam = None
        self._width = None
        self._chebcr = None

    def _init_ambient(self,
                      n: int
                      ) -> None:
        """Initialize a polytope covering R^n.

        Parameters
        ----------
        n : int
            Dimension of the ambient space.

        Raises
        ------
        TypeError
            If the argument `n` is of the wrong type.
        ValueError
            If the provided ambient dimension `n` is not a positive integer.
        """

        def _validate_inputs(n: int) -> None:
            """Validate the inputs for polytope initialization covering R^n.

            Raises
            ------
            TypeError
                If the argument `n` is of the wrong type.
            ValueError
                If the provided ambient dimension `n` is not a positive integer.
            """
            if not isinstance(n, int):
                raise TypeError(f"Dimension 'n' must be a positive integer, received {n} of type '{type(n).__name__}'")
            if n <= 0:
                raise ValueError(f"Dimension 'n' must be a positive integer, got n={n}")

        _validate_inputs(n)

        self._vrepr = (np.empty((0, n)), np.vstack((np.eye(n), -np.ones(n))))
        self._hrepr = (np.empty((0, n + 1)), np.empty((0, n + 1)))
        self._is_empty = False
        self._is_degen = True
        self._is_bounded = False
        self._is_full_dim = True
        self._is_pointed = False
        self._is_singleton = False
        self._dim = n
        self._vol = np.inf
        self._diam = np.nan
        self._width = np.inf
        self._chebcr = (np.full(n, np.nan), np.inf)

    @property
    def vrepr(self) -> tuple[NDArray, NDArray]:
        """V-representation of the polytope as a tuple (verts, rays)"""
        if self._vrepr is None and CFG.on_poly_convert_():
            verts, rays = enum_gens(self.Ab, self.Ab_eq)
            self._vrepr = (verts, rays)
        return self._vrepr

    @vrepr.setter
    def vrepr(self, value: tuple[NDArray, NDArray]) -> None:
        """Set the V-representation of the polytope as a tuple (verts, rays)"""
        self._vrepr = value
        match CFG.on_property_assign:
            case 'pass':
                pass
            case 'minimal':
                self.minimal(which_repr='vrepr')
            case _:
                raise ValueError(f"Unknown value '{CFG.on_property_assign}' for 'on_property_assign' config setting")

    @property
    def hrepr(self) -> tuple[NDArray, NDArray]:
        """H-representation of the polytope as a tuple (A, b)"""
        if self._hrepr is None and CFG.on_poly_convert_():
            Ab, Ab_eq = enum_facets(self.verts, self.rays)
            self._hrepr = (Ab, Ab_eq)
        return self._hrepr

    @hrepr.setter
    def hrepr(self, value: tuple[NDArray, NDArray]) -> None:
        """Set the H-representation of the polytope as a tuple (A, b)"""
        self._hrepr = value
        match CFG.on_property_assign:
            case 'pass':
                pass
            case 'minimal':
                self.minimal(which_repr='hrepr')
            case _:
                raise ValueError(f"Unknown value '{CFG.on_property_assign}' for 'on_property_assign' config setting")

    @property
    def n(self) -> int:
        """Dimension of the ambient space"""
        if self._vrepr is not None:
            return self.verts.shape[1]
        if self._hrepr is not None:
            return self.A.shape[1]
        raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                         "V-representation or H-representation")

    @property
    def verts(self) -> NDArray:
        """Vertices of the polytope"""
        return self.vrepr[0]

    @property
    def k(self) -> int:
        """Number of vertices in the V-representation of the polytope"""
        return self.verts.shape[0]

    @property
    def rays(self) -> NDArray:
        """Rays of the polytope"""
        return self.vrepr[1]

    @property
    def k_rays(self) -> int:
        """Number of rays in the V-representation of the polytope"""
        return self.rays.shape[0]

    @property
    def Ab(self) -> NDArray:
        """Matrix Ab in the H-representation of the polytope (Ab x <= 0, where Ab = [A | b])"""
        return self.hrepr[0]

    @property
    def A(self) -> NDArray:
        """Matrix A in the H-representation of the polytope (Ax <= b)"""
        return self.Ab[:, :-1]

    @property
    def b(self) -> NDArray:
        """Vector b in the H-representation of the polytope (Ax <= b)"""
        return self.Ab[:, -1]

    @property
    def m(self) -> int:
        """Number of half-spaces in the H-representation of the polytope"""
        return self.Ab.shape[0]

    @property
    def Ab_eq(self) -> NDArray:
        """Matrix Ab_eq in the H-representation of the polytope (Ab_eq x = 0, where Ab_eq = [A_eq | b_eq])"""
        return self.hrepr[1]

    @property
    def A_eq(self) -> NDArray:
        """Matrix A_eq in the H-representation of the polytope (A_eq x = b_eq)"""
        return self.Ab_eq[:, :-1]

    @property
    def b_eq(self) -> NDArray:
        """Vector b_eq in the H-representation of the polytope (A_eq x = b_eq)"""
        return self.Ab_eq[:, -1]

    @property
    def m_eq(self) -> int:
        """Number of equality constraints in the H-representation of the polytope"""
        return self.Ab_eq.shape[0]

    @property
    def is_empty(self) -> bool:
        """Check whether the polytope is empty (i.e., has no points)"""
        if self._is_empty is None:
            if self._vrepr is not None:
                self._is_empty = self.k == 0 and self.k_rays == 0
            elif self._hrepr is not None:
                if np.array_equal(self.Ab, np.array([[0] * self.n + [-1]])) and self.m_eq == 0:
                    self._is_empty = True
                else:
                    res = solve_lp(np.zeros(self.n), self.A, self.b, self.A_eq, self.b_eq)
                    self._is_empty = res.status == Status.INFEASIBLE
            else:
                raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                                 "V-representation or H-representation")
        return self._is_empty

    @property
    def is_degen(self) -> bool:
        """Check whether the polytope is degenerate"""
        if self._is_degen is None:
            raise NotImplementedError("This property is not yet implemented")
        return self._is_degen

    @property
    def is_bounded(self) -> bool:
        """Check whether the polytope is bounded"""
        if self._is_bounded is None:
            if self._vrepr is not None:
                self._is_bounded = self.k_rays == 0 or np.allclose(self.rays, 0, rtol=CFG.rtol, atol=CFG.atol)
            elif self._hrepr is not None:
                res_feas = solve_lp(np.zeros(self.n), self.A, self.b, self.A_eq, self.b_eq)
                if res_feas.status == Status.INFEASIBLE:
                    self._is_bounded = True
                else:  # FIXME: I think this can be replaced by a single recession-cone LP
                    for i in range(self.n):
                        for sign in (1, -1):
                            c = np.zeros(self.n)
                            c[i] = sign
                            res_rec = solve_lp(c, self.A, np.zeros(self.m), self.A_eq, np.zeros(self.m_eq), bounds=[(-1.0, 1.0)] * self.n)
                            if res_rec.success and res_rec.value < -CFG.atol:
                                self._is_bounded = False
                                break
                        if self._is_bounded is False:  # NOTE: Distinguish from `None` case
                            break
                    else:
                        self._is_bounded = True
            else:
                raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                                 "V-representation or H-representation")
        return self._is_bounded

    @property
    def is_full_dim(self) -> bool:
        """Check whether the polytope is full-dimensional"""
        if self._is_full_dim is None:
            if self._dim is not None:
                self._is_full_dim = self.dim == self.n
            elif self._hrepr is not None and self.m_eq > 0 and not np.allclose(self.Ab_eq, 0, rtol=CFG.rtol, atol=CFG.atol):  # Ignore trivial constraint
                self._is_full_dim = False
            elif self._vrepr is not None:
                diff_verts = self.verts[1:] - self.verts[0] if self.k >= 2 else self.verts
                M = np.vstack((diff_verts, self.rays))
                self._is_full_dim = np.linalg.matrix_rank(M, tol=CFG.atol) == self.n
            elif self.is_empty:  # FIXME: This now has a side-effect; is that what we want?
                self._is_full_dim = False
            elif self._hrepr is not None:  # No equality constraints: find any implicit ones
                _, Ab_eq = find_implicit(self.Ab, self.Ab_eq)
                self._is_full_dim = Ab_eq.size == 0
            else:
                raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                                 "V-representation or H-representation")
        return self._is_full_dim

    @property
    def is_pointed(self) -> bool:
        """Check whether the polytope is pointed (i.e., contains at least one vertex)"""
        if self._is_pointed is None:
            raise NotImplementedError("This property is not yet implemented")
        return self._is_pointed

    @property
    def is_singleton(self) -> bool:
        """Check whether the polytope is a singleton (i.e., contains a single point)"""
        if self._is_singleton is None:
            if self._vrepr is not None:
                if self.k == 1 and self.k_rays == 0:
                    self._is_singleton = True
                else:
                    verts, rays = minimize_vrepr(self.verts, self.rays)
                    self._is_singleton = verts.shape[0] == 1 and rays.size == 0
            elif self._hrepr is not None:
                if self.m == 0 and np.array_equal(self.A_eq, np.eye(self.n)):
                    self._is_singleton = True
                else:
                    if self.is_empty:
                        self._is_singleton = False
                    else:
                        for i in range(self.n):
                            c = np.zeros(self.n)
                            c[i] = 1
                            res_min = solve_lp(c, self.A, self.b, self.A_eq, self.b_eq)
                            if not res_min.success or res_min.status == Status.UNBOUNDED:
                                self._is_singleton = False
                                break
                            res_max = solve_lp(-c, self.A, self.b, self.A_eq, self.b_eq)
                            if not res_max.success or res_max.status == Status.UNBOUNDED:
                                self._is_singleton = False
                                break
                            if not np.isclose(-res_max.value, res_min.value, rtol=CFG.rtol, atol=CFG.atol):
                                self._is_singleton = False
                                break
                        else:
                            self._is_singleton = True
            else:
                raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                                 "V-representation or H-representation")
        return self._is_singleton

    @property
    def dim(self) -> int:
        """Dimension of the polytope"""
        if self._dim is None:
            raise NotImplementedError("This property is not yet implemented")
        return self._dim

    @property
    def vol(self) -> float:
        """Volume of the polytope. Returns `np.inf` for unbounded polytopes and 0 for empty or lower-dimensional polytopes."""
        if self._vol is None:
            if self.is_empty or self.is_singleton or not self.is_full_dim:
                self._vol = 0
            elif not self.is_bounded:
                self._vol = np.inf
            else:
                raise NotImplementedError("Volume computation for full-dimensional bounded polytopes is not implemented yet")
        return self._vol

    @property
    def diam(self) -> float:
        """Geometric diameter of the polytope. For the combinatorial diameter, see method `comb_diam`."""
        if self._diam is None:
            raise NotImplementedError("This property is not yet implemented")
        return self._diam

    @property
    def width(self) -> float:
        """Width of the polytope (i.e., smallest distance between two parallel supporting hyperplanes that enclose the polytope)"""
        if self._width is None:
            raise NotImplementedError("This property is not yet implemented")
        return self._width

    @property
    def chebcr(self) -> tuple[NDArray, float]:
        """Chebyshev center and radius of the largest inscribed ball in the polytope"""
        if self._chebcr is None:
            if self.is_empty:
                self._chebcr = (np.full(self.n, np.nan), np.nan)
            else:
                raise NotImplementedError("Chebyshev center computation for non-empty polytopes is not implemented yet")
        return self._chebcr

    @property
    def chebc(self) -> NDArray:
        """Chebyshev center of the largest inscribed ball in the polytope. Returns NaN values if the center is ambiguous or not well-defined (e.g., for empty or unbounded polytopes)."""
        return self.chebcr[0]

    @property
    def chebr(self) -> float:
        """Chebyshev radius of the largest inscribed ball in the polytope. Returns NaN if the radius is not well-defined (e.g., for empty polytopes) and can return `np.inf` for certain unbounded polytopes."""
        return self.chebcr[1]

    @classmethod
    def from_bounds(cls,
                    lb: ArrayLike | EllipsisType,
                    ub: ArrayLike,
                    ) -> Self:
        """Create a polytope from upper and lower bounds on each coordinate. See `pes.poly_from_bounds` for further documentation."""
        if lb is ...:
            ub = np.atleast_1d(ub_received := ub)
            if np.any(ub < 0):
                raise ValueError(f"Symmetric upper bounds must be non-negative, received {ub_received}")
            lb = -ub
        lower, upper = np.atleast_1d(lb), np.atleast_1d(ub)
        if lower.ndim != 1 or upper.ndim != 1:
            raise ValueError(
                f"Lower and upper bounds must be 1D arrays of the same size, but received "
                f"lb={lower.shape}, ub={upper.shape}"
            )
        if lower.size == 0 and upper.size == 0:
            lower, upper = np.array([-np.inf]), np.array([np.inf])
        elif lower.size == 0:
            lower = np.full(upper.shape, -np.inf)
        elif upper.size == 0:
            upper = np.full(lower.shape, np.inf)
        elif lower.size != upper.size:
            raise ValueError(
                f"Lower and upper bounds must be 1D arrays of the same size, but received "
                f"lb={lower.shape}, ub={upper.shape}"
            )
        if np.isnan(lower).any() or np.isnan(upper).any():
            raise ValueError("Lower and upper bounds cannot contain NaN values")
        n = lower.size

        if (lower == np.inf).any() or (upper == -np.inf).any():
            return cls(n=n)
        if ((lower > upper) & ~np.isclose(lower, upper, rtol=CFG.rtol, atol=CFG.atol)).any():
            return cls(n=n)

        is_eq = np.isclose(lower, upper, rtol=CFG.rtol, atol=CFG.atol)
        lb_is_finite, ub_is_finite = np.isfinite(lower), np.isfinite(upper)
        is_bounded = ~is_eq & lb_is_finite & ub_is_finite
        lb_only = ~is_eq & lb_is_finite & ~ub_is_finite
        ub_only = ~is_eq & ~lb_is_finite & ub_is_finite
        is_unbounded = ~is_eq & ~lb_is_finite & ~ub_is_finite

        I = np.eye(n)  # pylint: disable=invalid-name # noqa: E741
        ub_idx, lb_idx, eq_idx = (np.where(ub_is_finite & ~is_eq)[0],
                                  np.where(lb_is_finite & ~is_eq)[0],
                                  np.where(is_eq)[0])
        Ab = np.vstack((
            np.column_stack(( I[ub_idx],  upper[ub_idx])),
            np.column_stack((-I[lb_idx], -lower[lb_idx])),
        )) if ub_idx.size or lb_idx.size else np.empty((0, n + 1))
        Ab_eq = np.column_stack((I[eq_idx], lower[eq_idx])
                                ) if eq_idx.size else np.empty((0, n + 1))

        anchor = np.where(lb_is_finite, lower, np.where(ub_is_finite, upper, 0.0))
        verts = np.array(list(iterproduct(*[
            (anchor[i], upper[i]) if is_bounded[i] else (anchor[i],) for i in range(n)
        ])), dtype=float)
        rays = np.vstack((
             I[lb_only | is_unbounded],
            -I[ub_only | is_unbounded],
        )) if (lb_only | ub_only | is_unbounded).any() else np.empty((0, n))

        with algo_options(on_property_assign='pass'):
            polytope = cls(verts, rays=rays)
        polytope._hrepr = (Ab, Ab_eq)
        polytope._is_empty = False
        polytope._is_singleton = bool(is_eq.all())
        polytope._is_bounded = bool(~(lb_only | ub_only | is_unbounded).any())
        polytope._is_degen = bool(is_eq.any() or not polytope._is_bounded)
        polytope._is_full_dim = bool(~is_eq.any())
        polytope._is_pointed = bool(~is_unbounded.any())
        polytope._dim = int(n - is_eq.sum())

        if is_eq.any():
            polytope._vol = 0.0
        elif not polytope._is_bounded:
            polytope._vol = np.inf
        else:
            polytope._vol = float(np.prod(upper - lower))

        if polytope._is_singleton:
            polytope._chebcr = (lower.copy(), 0.0)
        elif not polytope._is_full_dim:
            bounds_is_finite = lb_is_finite & ub_is_finite
            midpoints = np.full(n, np.nan)
            midpoints[bounds_is_finite] = (lower[bounds_is_finite] + upper[bounds_is_finite]) / 2
            polytope._chebcr = (np.where(is_eq, lower, midpoints), 0.0)
        else:
            bounds_is_finite = lb_is_finite & ub_is_finite
            midpoints = np.full(n, np.nan)
            midpoints[bounds_is_finite] = (lower[bounds_is_finite] + upper[bounds_is_finite]) / 2
            chebc = np.where(is_eq, lower, midpoints)
            chebr = float(np.min(np.where(bounds_is_finite & ~is_eq, (upper - lower) / 2, np.inf)))
            polytope._chebcr = (chebc, chebr)

        return polytope

    # untested/unverified
    @classmethod
    def from_norm(cls,
                  n: int,
                  bound: float,
                  ord: Literal[1, 'inf'] = 1,
                  ) -> Self:
        """Create a polytope from a bound on a 1-norm or inf-norm. See `pes.poly_from_norm` for more details."""
        if not isinstance(n, int):
            raise TypeError(f"Ambient dimension `n` must be an integer, recevied {n}")
        if n < 1:
            raise ValueError(f"Ambient dimention `n` must be strictily positive, received {n}")
        if bound < 0:
            raise ValueError(f"Bound `bound` must be non-negative positive, received {bound}")

        match ord:
            case 1:
                if bound == 0:
                    return cls.from_point(np.zeros(n))

                signs = np.array(list(iterproduct((-1, 1), repeat=n)))
                verts = bound * np.vstack((np.eye(n), -np.eye(n)))
                Ab = np.column_stack((signs, np.full(signs.shape[0], bound)))

                with algo_options(on_property_assign='pass'):
                    polytope = cls(verts)
                polytope._hrepr = (Ab, np.empty((0, n + 1)))

                polytope._is_empty = False
                polytope._is_degen = False
                polytope._is_bounded = True
                polytope._is_full_dim = True
                polytope._is_pointed = True
                polytope._is_singleton = False

                polytope._dim = n
                polytope._vol = float((2 * bound) ** n / factorial(n))
                polytope._diam = 2 * bound
                polytope._width = 2 * bound / np.sqrt(n)
                polytope._chebcr = (np.zeros(n), bound / np.sqrt(n))

                return polytope
            case 'inf' | np.inf:
                return cls.from_bounds(..., [bound for _ in range(n)])
            case _:
                raise ValueError(f"Unknown norm order '{ord}', must be 1 or 'inf'")

    @classmethod
    def from_point(cls,
                   point: ArrayLike,
                   ) -> Self:
        """Create a singleton polytope containing the given point. See `pes.poly_from_point` for further documentation."""
        point = np.atleast_1d(point)
        if point.ndim != 1:
            raise ValueError(f"Point must be a 1D array, but received an array of shape {point.shape}")
        if not np.isfinite(point).all() or np.isnan(point).any():
            raise ValueError(f"Point vector cannot contain inf or NaN values, received point={point}")
        n = point.size

        with algo_options(on_property_assign='pass'):
            polytope = cls(point)
        polytope._hrepr = (np.empty((0, n + 1)),
                           np.column_stack((np.eye(n), point)))
        polytope._is_empty = False
        polytope._is_singleton = True
        polytope._is_bounded = True
        polytope._is_degen = True
        polytope._is_full_dim = False
        polytope._is_pointed = True
        polytope._dim = 0
        polytope._vol = 0
        polytope._diam = 0
        polytope._width = 0
        polytope._chebcr = (point.copy(), 0)

        return polytope

    __array_ufunc__ = None  # Disable NumPy ufuncs to trigger fallback to dunder methods

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Invoked when `copy.deepcopy` is called on the object"""
        return self.copy(deepcopy=True, memo=memo)

    def __matmul__(self, M: NDArray) -> Self:
        """Matrix multiplication with a matrix `M`. See method `Polytope.mat_mul()` for more details."""
        if not isinstance(M, np.ndarray):
            raise TypeError(f"Matrix multiplication is only defined with a NumPy array, but received object of type '{type(M).__name__}'")
        raise InvalidOperationError("Right-hand matrix multiplication is not defined for polytopes. Only left-hand matrix multiplication is allowed by reversing the order of operands (i.e., use 'M @ poly' instead of 'poly @ M').")

    def __rmatmul__(self, M: NDArray) -> Self:
        """Matrix multiplication with a matrix `M`. See method `Polytope.mat_mul()` for further documentation."""
        return self.mat_mul(M, in_place=False)

    def __add__(self, other: Polytope | ArrayLike) -> Self:
        """Compute the Minkoswski sum between two polytopes, or between a subspace/affine subset. See method `Polytope.mink_sum()` for further documentation."""
        if not isinstance(other, Polytope):
            return self.translate(other, in_place=False)
        else:
            return self.mink_sum(other, in_place=False)

    def __iadd__(self, other: Polytope | ArrayLike) -> Self:
        """Compute the Minkoswski sum between another polytope, or between a subspace/affine subset, performing the operation in place. See method `Polytope.mink_sum()` for further documentation."""
        if not isinstance(other, Polytope):
            return self.translate(other, in_place=True)
        else:
            return self.mink_sum(other, in_place=True)

    def __and__(self, other: Polytope | Subspace) -> Self:  # TODO: Add affine subset
        """Compute the intersection with another polytope, subspace, or affine subset. See method `Polytope.intersect()` for more details."""
        return self.intersect(other, in_place=False)

    def __iand__(self, other: Polytope | Subspace) -> Self:  # TODO: Add affine subset
        """Compute the intersection with another polytope, subspace, or affine subset. See method `Polytope.intersect()` for more details."""
        return self.intersect(other, in_place=True)

    def __pow__(self, other: Polytope | int) -> Self:
        """Compute the Cartesian product between two polytopes, or bewteen the polytope and itself `other` times. See method `Polytope.cart_prod()` for further documentation."""
        return self.cart_prod(other, in_place=False)

    def __rpow__(self, other: Polytope) -> Self:
        """Compute the Cartesian product between two polytopes, or bewteen the polytope and itself `other` times. See method `Polytope.cart_prod()` for further documentation."""
        if isinstance(other, int):
            raise InvalidOperationError("Cartesian product `int` ** `poly` is not a valid operation. Perhaps you meant to reverse the order of the operands?")
        return self.cart_prod(other, in_place=False)

    def __ipow__(self, other: Polytope) -> Self:
        """Compute the Cartesian product between two polytopes, or bewteen the polytope and itself `other` times. See method `Polytope.cart_prod()` for further documentation."""
        return self.cart_prod(other, in_place=False)

    def __sub__(self, other: Polytope) -> Self:
        """Compute the Pontryagin difference between two polytopes. See method `Polytope.pont_diff()` for further documentation."""
        return self.pont_diff(other, in_place=False)

    def __isub__(self, other: Polytope) -> Self:
        """Compute the Pontryagin difference between two polytopes, performing the operation in place. See method `Polytope.pont_diff()` for further documentation."""
        return self.pont_diff(other, in_place=True)

    def __str__(self) -> str:
        """Description of the polytope in either V-represenation or H-representation"""
        header = self._str_header()
        if self._hrepr is not None:
            return header + "\n" + self._str_hrepr()
        if self._vrepr is not None:
            return header + "\n" + self._str_vrepr()
        raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                         "V-representation or H-representation")

    # [untested/unverified]
    def _str_header(self) -> str:
        if self.is_empty:
            return f"Empty polytope in R^{self.n}"
        if self.is_singleton:
            return f"Singleton polytope in R^{self.n}"
        if not self.is_bounded:
            if not self.is_full_dim:
                return f"Unbounded lower dimensional polytope in R^{self.n}"
            return f"Unbounded polytope in R^{self.n}"
        if not self.is_full_dim:
            return f"Lower dimensional polytope in R^{self.n}"
        # if self.is_full_space:
        #     return f"Full space polytope in R^{self.n}"
        return f"Polytope in R^{self.n}"

    # [untested/unverified]
    def _str_vrepr(self, to_dtype: Optional[Literal['float', 'int']] = None) -> str:
        """"Description of the polytope in V-represntation"""
        try:
            if to_dtype is None:
                verts, rays = self.vrepr
            elif to_dtype in {'int', 'float'}:
                verts, rays = self.verts.astype(dtype := int if to_dtype == 'int' else float), self.rays.astype(dtype)
            else:
                raise ValueError(f"Unrecognized value '{to_dtype}' for 'to_dtype'")
        except ConversionError as e:
            raise ConversionError(f"Converting the polytope to V-representation for printing failed: {e}") from e
        edgeitems = (edge
                     if np.get_printoptions()['threshold'] < (edge := np.get_printoptions()['edgeitems'])
                     else None)
        if verts.size != 0:
            verts_lines = format_as_set([str(np.atleast_2d(vert).T + np.zeros((self.n, 1), dtype=vert.dtype))
                                         for vert in (sorted(verts)
                                                      if self.n == 1
                                                      else verts)], edgeitems).splitlines()  # Add array of zeros to avoid `-0.` in print output
            nlines = len(verts_lines)
            idx_text = nlines // 2
            conv_lines = ["     " if idx != idx_text else "conv " for idx in range(nlines)]
            comb_verts = "\n".join(["".join(line) for line in zip(conv_lines, verts_lines)])
        else:
            comb_verts = None
        if rays.size != 0:
            rays_lines = format_as_set([str(np.atleast_2d(ray).T + np.zeros((self.n, 1), dtype=rays.dtype))
                                        for ray in (sorted(rays)
                                                    if self.n == 1
                                                    else rays)], edgeitems).splitlines()  # Add array of zeros to avoid `-0.` in print output
            if comb_verts is None:
                nlines = len(rays_lines)
                idx_text = nlines // 2
            nonneg_lines = ["       " if idx != idx_text else "nonneg " for idx in range(nlines)]
            comb_rays = "\n".join(["".join(line) for line in zip(nonneg_lines, rays_lines)])
        else:
            comb_rays = None
        if comb_verts is not None and comb_rays is not None:
            comb = "\n".join(["".join(line) for line in zip(
                comb_verts.splitlines(),
                ["   " if idx != idx_text else " + " for idx in range(nlines)],
                comb_rays.splitlines())])
        elif comb_verts is not None:
            comb = comb_verts
        elif comb_rays is not None:
            comb = comb_rays
        else:  # This must be an empty polytope
            comb = "{/}"
        return comb

    # [untested/unverified]
    # pylint: disable=invalid-name
    # FIXME: Instead of `Optional`, this should probably just tbe the same string default 'same'
    def _str_hrepr(self, to_dtype: Optional[Literal['float', 'int']] = None) -> str:
        """"Description of the polytope in H-represntation"""
        try:
            if to_dtype is None:
                A, b, A_eq, b_eq = self.A, self.b, self.A_eq, self.b_eq
            elif to_dtype in {'int', 'float'}:
                dtype = int if to_dtype == 'int' else float
                A, b, A_eq, b_eq = (self.A.astype(dtype),
                                    self.b.astype(dtype),
                                    self.A_eq.astype(dtype),
                                    self.b_eq.astype(dtype))
            else:
                raise ValueError(f"Unrecognized value '{to_dtype}' for 'to_dtype'")
        except ImportError as e:
            raise ConversionError(f"Converting the polytope to H-representation for printing failed: {e}") from e
        if A.size != 0:
            A_as_str = str(A + np.zeros_like(A)).splitlines()  # Add array of zeros to avoid `-0.` in print output
            nlines = len(A_as_str)
            idx_text = nlines - (1 if nlines <= 2 else 2)
            A_lines = [pad(line, len(A_as_str[-1])) for line in A_as_str]
            x_lines = [" |    " if idx != idx_text else " x <= " for idx in range(nlines)]
            b_lines = str(np.atleast_2d(b).T + np.zeros((b.size, 1), dtype=b.dtype)).splitlines()  # Add array of zeros to avoid `-0.` in print output
            comb_Ab = "\n".join(["".join(line) for line in zip(A_lines, x_lines, b_lines)])
        else:
            comb_Ab = None
        if A_eq.size != 0:
            A_eq_as_str = str(A_eq + np.zeros_like(A_eq)).splitlines()  # Add array of zeros to avoid `-0.` in print output
            nlines_eq = len(A_eq_as_str)
            idx_text_eq = nlines_eq - (1 if nlines_eq <= 2 else 2)
            A_eq_lines = [pad(line, len(A_eq_as_str[-1])) for line in A_eq_as_str]
            x_eq_lines = [" |    " if idx != idx_text_eq else " x == " for idx in range(nlines_eq)]
            b_eq_lines = str(np.atleast_2d(b_eq).T + np.zeros((b_eq.size, 1), dtype=b_eq.dtype)).splitlines()  # Add array of zeros to avoid `-0.` in print output
            comb_Ab_eq = "\n".join(["".join(line) for line in zip(A_eq_lines, x_eq_lines, b_eq_lines)])
        else:
            comb_Ab_eq = None
        if comb_Ab is not None and comb_Ab_eq is not None:
            if nlines == 1:
                comb_Ab = comb_Ab.replace("[[", " [" if nlines_eq != 1 else "[").replace("]]", "] " if nlines_eq != 1 else "]")
                if comb_Ab[-1] == " ":
                    comb_Ab = comb_Ab[:-1]
            if nlines_eq == 1:
                comb_Ab_eq = comb_Ab_eq.replace("[[", " [" if nlines != 1 else "[").replace("]]", "] " if nlines != 1 else "]")
            comb = "\n".join(["".join(line) for line in zip(comb_Ab.splitlines(), ['' if idx != (nlines - 1) else ',' for idx in range(nlines)])]) + "\nand\n" + comb_Ab_eq
        elif comb_Ab is not None:
            if nlines == 1:
                comb_Ab = comb_Ab.replace("[[", "[").replace("]]", "]")
            comb = comb_Ab
        elif comb_Ab_eq is not None:
            if nlines_eq == 1:
                comb_Ab_eq = comb_Ab_eq.replace("[[", "[").replace("]]", "]")
            comb = comb_Ab_eq
        else:  # This must be the entire ambient space
            comb = "No constraints on x"
        return comb

    def __repr__(self) -> str:
        """Return a representation of the polytopes attributes"""
        attrs = ", ".join(f"{key}={value}" for key, value in repr_items(self))
        return f"{type(self).__name__}({attrs})"

    def __format__(self, format_spec: str) -> str:
        """Format the printed description of the polytope based on a format specifier"""
        if format_spec == '':
            return str(self)

        which_debug, which_repr, to_dtype, edgeitems, formatter, sign = format_spec_to_opts(format_spec, valid_repr={'v', 'h'})

        if which_debug == 'r':
            return repr(self)
        if which_debug == '#':
            attrs = ",\n    ".join(f"{key}={value}" for key, value in repr_items(self, compact_ndarray=True))
            return f"{type(self).__name__}(\n    {attrs},\n)"

        comb = ""
        if which_debug == 'i':
            comb += self._str_header()
        if which_repr is None:
            return comb

        with np.printoptions(threshold=0 if edgeitems is not None else None,
                             edgeitems=edgeitems,
                             formatter=cast('Any', formatter),
                             sign=sign,
                             ):
            if which_repr == '':
                if self._hrepr is not None:
                    str_repr = self._str_hrepr(to_dtype=to_dtype)
                elif self._vrepr is not None:
                    str_repr = self._str_vrepr(to_dtype=to_dtype)
                else:
                    raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                                     "V-representation or H-representation")
            elif which_repr == 'v':
                str_repr = self._str_vrepr(to_dtype=to_dtype)
            elif which_repr == 'h':
                str_repr = self._str_hrepr(to_dtype=to_dtype)
            else:
                raise AssertionError(f"'which_repr' should only be '', 'v', or 'h', received {which_repr}")
        if 'E' in format_spec:
            str_repr = str_repr.replace('e', 'E')
        comb += ("" if len(comb) == 0 else "\n") + str_repr

        return comb

    # [untested/unverified]
    def cart_prod(self,
                  other: Polytope | int,
                  in_place: bool = True,
                  ) -> Self:
        r"""Cartesian product between the polytope and another polytope, or between itself `other` times when provided as an integer.

        Parameters
        ----------
        other : Polytope or int
            Polytope with which to compute the Cartesian product. If an integer is provided, this is taken as the product with itself `other` times, and the resulting polytope will have dimension `n` * `other`.
        in_place : bool, default=True
            Whether to apply the Cartesian product in place, or to return a new polytope

        Returns
        -------
        poly : Polytope
            The polytope resulting from the Cartesian product
        
        Raises
        ------
        TypeError
            If `other` is not a Polytope or an integer
        ValueError
            If `other` is an integer, but not striclty positive
            
        Examples
        --------
        >>> poly = pes.poly_from_bounds(-2, 5)
        >>> poly_3d = poly ** 3
        >>> print(poly_3d)
        Polytope in R^3
        [[ 1.  0.  0.]  |    [[5.]
         [-1.  0.  0.]  |     [2.]
         [ 0.  1.  0.]  |     [5.]
         [ 0. -1.  0.]  |     [2.]
         [ 0.  0.  1.]  x <=  [5.]
         [ 0.  0. -1.]] |     [2.]]
        """
        if not isinstance(other, (Polytope, int)):
            raise TypeError(f"Parameter `other` should be a polytope or integer, received {type(other).__name__}")
        if isinstance(other, int) and other < 1:
            raise ValueError(f"Parameter `other` should be a stricly positive integer, received {other}")

        obj = self if in_place else self.copy()
        match other:
            case Polytope():
                raise NotImplementedError("Cartesian product with another polytope is not yet implemented")
            # TODO: Check to see if this remains minimal (or that minimalization step is required)
            case int():
                d = other
                if obj._hrepr is not None:
                    I_d = np.eye(d)
                    A_new, b_new = np.kron(I_d, self.A), np.tile(self.b, d)
                    A_eq_new, b_eq_new = np.kron(I_d, self.A_eq), np.tile(self.b_eq, d)
                    hrepr_new = (np.column_stack([A_new, b_new]), np.column_stack([A_eq_new, b_eq_new]))
                else: 
                    hrepr_new = None
                if obj._vrepr is not None:
                    if obj.k > 0:
                        idx = np.array(list(iterproduct(range(obj.k), repeat=d)), dtype=int)
                        verts_new = obj.verts[idx].reshape(obj.k ** d, d * obj.n)
                    else:
                        verts_new = np.empty((0, d * obj.n))
                    if obj.k_rays > 0:
                        rays_new = np.kron(np.eye(d, dtype=obj.rays.dtype), obj.rays)
                    else:
                        rays_new = np.empty((0, d * obj.n))
                    vrepr_new = (verts_new, rays_new)
                else:
                    vrepr_new = None
                if vrepr_new is None and hrepr_new is None:
                    raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                                     "V-representation or H-representation")
                obj._vrepr = vrepr_new
                obj._hrepr = hrepr_new

        return obj

    # [untested/unverified]
    # pylint: disable=protected-access
    def copy(self,
             deepcopy: bool = True,
             memo: Optional[dict[int, Any]] = None,
             ) -> Self:
        """Return a (deep)copy of the polytope.

        Parameters
        ----------
        deepcopy : bool, default=True
            If True, a deep copy of the polytope is returned (totally isolated from the original polytope). If False, a shallow copy is returned.
        memo : dict[int, Any], optional
            A dictionary of objects already copied during the current copying pass, used by `copy.deepcopy` to avoid infinite recursion when copying objects with circular references. If None, a new empty dictionary is created.

        Returns
        -------
        Polytope
            A (deep)copy of the polytope

        Warnings
        --------
        If `deepcopy` is set to False, the returned polytope will share references to the same underlying data as the original polytope. Modifications to the NumPy arrays (`verts`, `rays`, `Ab`, `Ab_eq`, and `chebc`) in either polytope will affect both polytopes.
        """
        if not deepcopy:
            return copy(self)

        memo = {} if memo is None else memo
        if id(self) in memo:
            return memo[id(self)]

        obj = copy(self)
        memo[id(self)] = obj

        if self._vrepr is not None:
            obj._vrepr = (self.verts.copy(), self.rays.copy())
        if self._hrepr is not None:
            obj._hrepr = (self.Ab.copy(), self.Ab_eq.copy())
        if self._chebcr is not None:
            obj._chebcr = (self.chebc.copy(), self.chebr)

        return obj

    # [untested/unverified]
    def intersect(self,
                  other: Polytope | Subspace,  # TODO: Add AffineSubset
                  in_place: bool = True,
                  ) -> Self:
        """Compute the intersection with another polytope, subspace, or affine subset.
        
        Parameters
        ----------
        other : Polytope, Subspace, or AffineSubset
            Object to perform the intersection with
        in_place : bool, default=True
            Whether to modify the object in place, or to return a modified copy

        Returns
        -------
        poly : Polytope
            The polytope resulting from the intersection

        Raises
        ------
        TypeError
            If `other` is not a polytope, subspace, or affine subset
        DimensionError
            If `other` has a different ambient dimension `n`
        """
        if not isinstance(other, (Polytope, Subspace)):
            raise TypeError(f"Object `other` must be a polytope, subspace, or affine subset, received '{type(other).__name__}'")
        if self.n != other.n:
            raise DimensionError(f"Both objects must have the same ambient dimension, received self.n={self.n}, other.n={other.n}")

        obj = self if in_place else self.copy()
        match other:
            case Polytope():
                obj.hrepr = (np.vstack([obj.Ab, other.Ab]), np.vstack([obj.Ab_eq, other.Ab_eq]))
            case Subspace():
                raise NotImplementedError("Intersection with a subspace is currently not implemented")

        obj._vrepr = None

        obj._is_empty = True if (obj._is_empty or other._is_empty) else None
        obj._is_degen = None  # FIXME: Private attribute should be removed
        obj._is_bounded = True if (obj._is_bounded or other._is_bounded) else None
        obj._is_full_dim = False if (not obj._is_full_dim or not other._is_full_dim) else None
        obj._is_pointed = True if (obj._is_pointed or other._is_pointed) else None
        obj._is_singleton = None

        obj._dim = None
        obj._vol = None
        obj._diam = None
        obj._width = None
        obj._chebcr = None

        return obj

    # [untested/unverified]
    # pylint: disable=protected-access
    def mat_mul(self,
                M: NDArray,
                calc_chebcr: bool = False,
                in_place: bool = True,
                ) -> Self:
        """Matrix multiplication with a matrix `M`.

        Parameters
        ----------
        M : NDArray
            A matrix to multiply the polytope by
        calc_chebcr : bool, default=False
            Whether to recalculate the Chebyshev center and radius after the multiplication by solving an LP
        in_place : bool, default=True
            If True, the polytope is modified in place

        Returns
        -------
        Polytope
            The resulting polytope after the matrix multiplication

        Raises
        ------
        TypeError
            If `M` is not a NumPy array
        ValueError
            If `M` is not a valid matrix
        DimensionError
            If `M` has incompatible dimensions for multiplication with the polytope
        """
        if not isinstance(M, np.ndarray):
            raise TypeError(f"Input 'M' must be a NumPy array, but received an object of type '{type(M).__name__}'")
        if not np.isfinite(M).all() or np.isnan(M).any():
            raise ValueError("Input 'M' must not contains NaN or inf values")
        if not M.ndim == 2:
            raise ValueError(f"Input matrix 'M' must be 2-dimensional, recieved shape={M.shape}")
        if M.shape[1] != self.n:
            raise DimensionError(f"Input matrix 'M' must be of size (m, {self.n}), received shape={M.shape}")

        vrepr, hrepr = self._vrepr, self._hrepr
        if vrepr is None and hrepr is None:
            raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                             "V-representation or H-representation")
        obj = self if in_place else self.copy()
        M_is_sing = is_sing(M)
        if vrepr is not None or M_is_sing:
            # FIXME: Should we use the `self._vrepr` instead?
            obj.vrepr = (obj.verts @ M.T, obj.rays @ M.T)
        if hrepr is not None:
            if M_is_sing:
                obj._hrepr = None
            else:
                obj.hrepr = (np.column_stack((obj.A @ np.linalg.inv(M), obj.b)),
                             np.column_stack((obj.A_eq @ np.linalg.inv(M), obj.b_eq)))

        if obj._dim is not None:
            obj._dim = obj._dim if not M_is_sing else None  # FIXME: Can we do better here?
        if obj._vol is not None:
            obj._vol = obj._vol * np.linalg.det(M) if not M_is_sing else (0 if is_square(M) else None)
        if obj._diam is not None:
            obj._diam = None  # FIXME: Maybe we can do better for `not is_square`?
        if obj._width is not None:
            obj._width = None if not M_is_sing else 0
        if obj._chebcr is not None:
            obj._chebcr = None  # FIXME: Apprantly, we can do better with solving an LP

        return obj

    def minimal(self,
                which_repr: Literal['both', 'vrepr', 'hrepr'] = 'both',
                in_place: bool = True,
                ) -> Self:
        """Return a minimal representation of the polytope by removing redundant vertices, rays, and facets"""
        obj = self if in_place else self.copy()
        if which_repr in {'vrepr', 'both'}:
            obj._vrepr = minimize_vrepr(obj.verts, obj.rays)
        if which_repr in {'hrepr', 'both'}:
            obj._hrepr = minimize_hrepr(obj.Ab, obj.Ab_eq)
        return obj

    def mink_sum(self,
                 other: Polytope,  # TODO: Add `Subspace | AffineSubset`
                 in_place: bool = True,
                 ) -> Self:
        """Compute the Minkoswski sum between two polytopes, or between a subspace/affine subset.
        
        Parameters
        ----------
        other : Polytope, Subspace, or AffineSubset
            Object to perform the Minkowski addition with. Note that if `other` is a non-trivial subspace of affine subset, the result will be guarenteed to be unbounded.
        in_place : bool, default=True
            If True, the polytope is modified in place

        Returns
        -------
        poly : Polytope
            The polytope resulting from the Minkowski addition

        Raises
        ------
        TypeError
            If `other` is not a polytope, subspace, or affine subset
        DimensionError
            If `other` has a different ambient dimension `n`
        """
        if not isinstance(other, Polytope):
            raise TypeError(f"Object `other` must be a polytope, subspace, or affine subset, received '{type(other).__name__}'")
        if self.n != other.n:
            raise DimensionError(f"Both polytopes must have the same ambient dimension, received self.n={self.n}, other.n={other.n}")

        obj = self if in_place else self.copy()
        if self.is_empty or other.is_empty:
            obj._init_empty(n=self.n)
            return obj

        # TODO: Add the specialized method in 2d `mink_sum_2d` by sorting vertices, in `spatial.py`
        verts_sum = (self.verts[:, np.newaxis, :] + other.verts[np.newaxis, : , :]).reshape(-1, self.n)
        rays_union = np.vstack((self.rays, other.rays))
        obj.vrepr = (verts_sum, rays_union)  # NOTE: By default, this minimizes the representation
        obj._hrepr = None

        obj._is_empty = False
        obj._is_degen = None
        obj._is_bounded = rays_union.size == 0
        if self._is_full_dim is not None or other._is_full_dim is not None:
            obj._is_full_dim = True if (self.is_full_dim or other.is_full_dim) else None
        if self._is_pointed is not None and other._is_pointed is not None:
            obj._is_pointed = True if (self.is_pointed and other.is_pointed) else None
        if self._is_singleton is not None and other._is_singleton is not None:
            obj._is_singleton = True if (self.is_singleton and other.is_singleton) else False

        if obj._dim is not None:
            obj._dim is None
        if obj._vol is not None:
            obj._vol = None  # TODO: Change this for Subspace/Subset
        if obj._diam is not None:
            obj._dim = None
        if obj._width is not None:
            obj._width = None
        if obj._chebcr is not None:
            obj._chebcr = None

        return obj

    # [untested/unverified]
    def pont_diff(self,
                  other: Polytope,
                  in_place: bool = True,
                  ) -> Self:
        """Compute the Pontryagin difference between two polytopes.
        
        Parameters
        ----------
        other : Polytope, Subspace, or AffineSubset
            Object to perform the Pontryagin difference with
        in_place : bool, default=True
            If True, the polytope is modified in place

        Returns
        -------
        poly : Polytope
            The polytope resulting from the Pontryagin difference

        Raises
        ------
        TypeError
            If `other` is not a polytope
        DimensionError
            If `other` has a different ambient dimension `n`
        """
        if not isinstance(other, Polytope):
            raise TypeError(f"Object `other` must be a polytope, received '{type(other).__name__}'")
        if self.n != other.n:
            raise DimensionError(f"Both polytopes must have the same ambient dimension, received self.n={self.n}, other.n={other.n}")

        obj = self if in_place else self.copy()
        rays_check = obj.A @ other.rays.T
        if np.any(rays_check > CFG.atol):
            obj._init_empty(n=self.n)
            return obj
        if not np.allclose(obj.A_eq @ other.verts.T, 0, atol=CFG.atol) or not np.allclose(obj.A_eq @ other.rays.T, 0, atol=CFG.atol):
            obj._init_empty(n=self.n)
            return obj

        # TODO: Add the specialized method in 2d `mink_sum_2d` by sorting vertices, in `spatial.py`
        # TODO: Implement the other fallback methods for when both are in `hrepr` represnetation
        deltas = np.zeros(self.m)
        for idx, a in enumerate(obj.A):
            deltas[idx] = np.max(other.verts @ a)
        obj._vrepr = None
        obj.hrepr = (np.column_stack((obj.A, obj.b - deltas)), obj.Ab_eq)

        obj._is_empty = None
        obj._is_degen = None
        obj._is_bounded = None
        if self._is_full_dim is not None or other._is_full_dim is not None:
            obj._is_full_dim = True if (self.is_full_dim or other.is_full_dim) else None
        if self._is_pointed is not None and other._is_pointed is not None:
            obj._is_pointed = True if (self.is_pointed and other.is_pointed) else None
        if self._is_singleton is not None and other._is_singleton is not None:
            obj._is_singleton = True if (self.is_singleton and other.is_singleton) else False

        obj._dim is None
        obj._vol = None
        obj._dim = None
        obj._width = None
        obj._chebcr = None

        return obj

    # [untested/unverified]
    # FIXME: Should I just call this `project` instead?
    def proj(self,
             onto: int | Sequence[int] | Subspace,  # TODO: Add AffineSubset
             keep_dims: bool = True,
             in_place: bool = True,
             ) -> Self:
        """Project the polytope onto one or a subset of the axes, a subspace, or an affine subset.
        
        Parameters
        ----------
        onto : int, Sequence of int, Subspace, or AffineSubset
            Object to project the polytope onto. When an integer or sequence is provided, the elements refer to the index of the axis to project onto.
        keep_dims : bool, default=True
            Whether to keep the ambient dimension of the original polytope. If set to `False`, the polytope will be mapped to the dimension of the subspace its projected onto.
        in_place : bool, default=True
            If True, the polytope is modified in place

        Returns
        -------
        poly : Polytope
            The polytope resulting from the projection

        Raises
        ------
        TypeError
            If `onto` is not a sequence of integers (without duplicates), or not a subspace or affince subset
        DimensionError
            If `onto` has a different ambient dimension `n`
        ValueError
            If one of the axis indices exceeds the number of axis `n`

        Notes
        -----
        When `onto` is a sequence, the order of the elements is preserved, meaning the axis can implicitly be reflected. For instance, `poly.proj([0, 1])` can yield a different polytope from  `poly.proj([1, 0])`.
        """
        if isinstance(onto, (int, tuple, list, range)):
            onto = as_list(onto)
            if any([not isinstance(elem, int) for elem in onto]):
                raise TypeError(f"Axes indices must be a sequence of integers, received {onto}")
            if max(onto) >= self.n:
                raise ValueError(f"Axes indices must be smaller then n={self.n}, received {onto}")
            if min(onto) < -self.n:
                raise ValueError(f"Negative axes indices must be no smaller then -n={-self.n}, received {onto}")
            if len(onto := [elem % self.n for elem in onto]) > len(set(elem % self.n for elem in onto)):
                raise ValueError(f"Axes indices must be unique, received {onto} (converted modulo n={self.n})")
        
        obj = self if in_place else self.copy()
        match onto:
            case Subspace():
                P = onto.proj_mat()
                if not keep_dims:
                    P = np.linalg.pinv(onto.basis).T @ P
                obj.vrepr = (self.verts @ P.T, self.rays @ P.T)
            case tuple() | list() | range():
                if keep_dims:
                    mask = ~np.isin(range(self.n), onto)
                    obj.verts[:, mask] = 0
                    obj.verts[:, onto] = obj.verts[:, np.array(onto)[np.argsort(onto)]]
                    obj.rays[:, mask] = 0
                    obj.rays[:, onto] = obj.rays[:, np.array(onto)[np.argsort(onto)]]
                    obj.vrepr = (obj.verts, obj.rays)
                else:
                    obj.vrepr = (obj.verts[:, onto], obj.rays[:, onto])
        obj._hrepr = None

        obj._is_empty = None
        obj._is_degen = None
        obj._is_bounded = None
        obj._is_full_dim = None
        obj._is_pointed = None
        obj._is_singleton = None

        obj._dim is None
        obj._vol = None
        obj._dim = None
        obj._width = None
        obj._chebcr = None

        return obj

    # pylint: disable=too-many-branches,too-many-statements
    def plot(self,
             color: Optional[ColorType | int] = None,
             alpha: float = 0.5,
             linewidth: Optional[float] = None,
             linestyle: str = '-',
             plot_edges: bool = True,
             annotate_verts: list[str] | bool = False,
             annotate_facets: list[str] | bool = False,
             label: Optional[str] = None,
             show: bool = True,
             ax: Optional[Axes1D | Axes | Axes3D] = None,
             ) -> Axes1D | Axes | Axes3D:
        """Plot the polytope. Only available when `self.n` ∈ {1, 2, 3}. Matplolib must be installed.

        Parameters
        ----------
        color : ColorType or int, optional
            Color of the polytope. If an integer is provided, the `color % len(cycle)`-th color from the active Matplotlib color cycle `cycle` is chosen. If not provided, the next color-in-line (as determined by Matplotlib) is automatically selected. Note that `ColorType` is an alias for options such as named colors (e.g., `blue`) or RGB(A) tuples `(r, g, b, a)`.
        alpha : float, default=0.5
            Transparency of the polytope
        linewidth : float, optional
            Linewidth of the edge when `plot_edges=True`. If `None`, the default linewidth will be used.
        linestyle : str, default='-'
            Linestyle of the edge when `plot_edges=True`. The default linestyle '-' is a solid line.
        plot_edges : bool, default=True
            Whether to plot the edges (equal to the boundary in 2d) of the polytope
        annotate_verts : list[str] or bool, default=False
            Whether to annotate the vertices. If `True`, an incremental annotation 0, 1, ... will be used. A custom list of annotations can be provided.
        annotate_facets : list[str] or bool, default=False
            Whether to annotate the facets. If `True`, an incremental annotation 0, 1, ... will be used. A custom list of annotations can be provided.
        label : str, optional
            Label shown in the legend. If provided, a legend is automatically added to `ax`.
        show : bool, default=True
            Whether to show the polytope using `plt.show()`
        ax : Axes1D, Axes, or Axes3D, optional
            An pre-defined axes object on which to plot (for plotting multiple convex regions)

        Returns
        -------
        ax : Axes1D, Axes, or Axes3D
            Axes object on which the polytope is plotted

        Raises
        ------
        ImportError
            When Matplotlib is not installed, or when pycddlib is not installed and the polytope is not initialized in both representations
        ValueError
            When `self.n` ∉ {1, 2, 3} or when the provided `ax` object does not match `self.n`

        Warnings
        --------
        To plot a polytope, both its V-representation and H-representation need to either be initialized, or need to be computed using pycddlib; as such, this can be a soft requirement in practice for plotting most user-defined polytopes.

        Notes
        -----
        *Side effects*
        - `self.is_empty` : Checks whether the polytope is empty (or computes and stores this when not determined prior)
        - `self.is_singleton` : If `n` is 1, checks whether the polytope is a singleton (or computes and stores this when not determined prior)
        - `self.is_bounded` : Checks whether the polytope is a singleton (or computes and stores this when not determined prior)
        - `self.vrepr` : If `n` is either 2 or 3, the vertices are retrieved (or computed and stored when not determined prior)
        - `self.hrepr` : If `n` is 3, the facets are are retrieved (or computed and stored when not determined prior)

        Examples
        --------
        >>> A = [[ 0,  1],
        ...      [-2,  0],
        ...      [ 1,  1],
        ...      [ 0, -1]]
        >>> b = [1, 1, 1, 0]
        >>> poly = pes.poly(A, b)
        >>> poly.plot()  # doctest: +SKIP
        .. image:: # FIXME
        """
        display_name = f"{type(self).__name__.lower()}"
        if self.is_empty:
            # FIXME: Here I should probably display some sort of warning
            ax, _ = get_axes_color(ax, None, self.n, display_name=display_name)
            return ax
        match self.n:
            case 1:
                ax, color = get_axes_color(ax, color, 1, display_name=display_name)
                verts_min, rays_min = minimize_vrepr(self.verts, self.rays)  # FIXME: I think this is overkill, could do something simpler
                if self.is_singleton:
                    # FIXME: Should be replaced by `ax.plot(edges, '.', color=color)`, but Axes1D needs to be updated to only take one argument
                    ax.scatter(verts_min[0], marker='o', linewidths=4, color=color, label=label)
                elif not self.is_bounded:
                    line = plot_line(ax,
                                     rays_min[0],
                                     (edges := verts_min[0]) if verts_min.shape[0] > 0 else None,
                                     color=color,
                                     alpha=alpha,
                                     linewidth=linewidth if linewidth is not None else 3,
                                     bidirectional=False if verts_min.shape[0] > 0 else True)
                    if label is not None:
                        line.set_label(label)
                else:
                    ax.plot(edges := [np.min(verts_min), np.max(verts_min)],
                            color=color,
                            alpha=alpha,
                            linewidth=linewidth,
                            linestyle=linestyle,
                            label=label)
                if annotate_facets:
                    # FIXME: Should I throw an error when len(annotate_facets) != 1?
                    annotation = (annotate_facets[0]
                                  if isinstance(annotate_facets, list)
                                  else "0")
                    ax.text(np.mean(edges), annotation, color='black')
                if plot_edges and (not self.is_singleton and verts_min.shape[0] > 0):
                    # FIXME: Should be replaced by `ax.plot(edges, '.', color=color)`, but Axes1D needs to be updated to only take one argument
                    ax.scatter(edges, color=color)
                if label is not None:
                    ax.legend()
            case 2:
                if not self.is_bounded:
                    raise NotImplementedError("Plotting unbounded polytopes is not yet implemented")
                    match self.dim:
                        case 0:
                            raise InvalidRepresentationError("Polytope is unbounded, but dimension is equal to 0, which should not be possible")
                        case 1:
                            raise NotImplementedError("MEthod is not yet implemented")
                        case _:
                            raise RuntimeError(f"Dimensions dim={self.dim} should not be greater then ambient dimension n={self.n}. This is either a bug or an invalid representation has been set.")
                ax, color = get_axes_color(ax, color, 2, display_name=display_name)
                verts_min, _ = minimize_vrepr(self.verts, self.rays) 
                plot_bounded_poly_2d(ax, verts_min, color, alpha, linewidth, linestyle, label, plot_edges)
                ax.autoscale_view()
                if annotate_facets:
                    for idx in range(self.m):
                        verts_facet = self.verts[np.isclose(self.A[idx, :] @ self.verts.T,
                                                            self.b[idx],
                                                            rtol=CFG.rtol,
                                                            atol=CFG.atol), :]
                        annotation = (annotate_facets[idx]
                                      if isinstance(annotate_facets, list)
                                      else f"{idx}")
                        ax.text((mean := np.mean(verts_facet, axis=0))[0],
                                mean[1],
                                annotation,
                                color='black')
                if label is not None:
                    ax.legend()
                if CFG.plot_aspect == 'equal':
                    ax.set_aspect('equal', adjustable='box')
            case 3:
                if not self.is_bounded:
                    raise NotImplementedError("Plotting unbounded polytopes is not yet implemented")
                ax, color = get_axes_color(ax, color, 3, display_name=display_name)
                verts_min, _ = minimize_vrepr(self.verts, self.rays) 
                for idx in range(self.m if self.m_eq == 0 else 1):  # FIXME: Maybe replace with dim?
                    verts_facet = verts_min[np.isclose(self.A[idx, :] @ verts_min.T,
                                                       self.b[idx],
                                                       rtol=CFG.rtol,
                                                       atol=CFG.atol), :] if self.m_eq == 0 else verts_min  # FIXME: Maybe replace with dim?
                    plot_bounded_facet_3d(ax, verts_facet, color, alpha, linewidth, linestyle, plot_edges)
                    if annotate_facets:
                        annotation = (annotate_facets[idx]
                                      if isinstance(annotate_facets, list)
                                      else f"{idx}")
                        ax.text((mean := np.mean(verts_facet, axis=0))[0],
                                 mean[1],
                                 mean[2],
                                 annotation,
                                 color='black')
                if label is not None:
                    handles, _ = ax.get_legend_handles_labels()
                    handles.append(Patch(facecolor=to_rgba(color, alpha=alpha),
                                         edgecolor=(to_rgba(color, alpha=1)
                                                    if plot_edges
                                                    else 'none'),
                                         linewidth=linewidth,
                                         linestyle=linestyle,
                                         label=label))
                    ax.legend(handles=handles)
                if CFG.plot_aspect == 'equal':
                    ax.set_box_aspect([ub - lb for lb, ub in (getattr(ax, f'get_{a}lim')() for a in 'xyz')])  # type: ignore[arg-type]
            case _:
                raise ValueError(f"Plotting is only supported for an n-d polytope with n <= 3, received n = {self.n}")

        if verts_min.size < self.verts.size:  # Plot non-minimal vertices in the interior or on the boundary
            ranks = [np.linalg.matrix_rank(np.vstack([self.A_eq, self.A[act]]), tol=CFG.atol)
                     for act in np.isclose(self.verts @ self.A.T, self.b, rtol=CFG.rtol, atol=CFG.atol)]
            verts_inside = self.verts[np.array(ranks) < max(ranks)]
            for vert in verts_inside:
                if self.n == 1:
                    # FIXME: Should be replaced by `ax.plot(*vert, '.', color=color)`, but Axes1D needs to be updated to only take one argument
                    ax.scatter(vert, color=color)
                else:
                    ax.plot(*vert, '.', color=color)

        if annotate_verts:
            for idx in range(self.k):
                annotation = (annotate_verts[idx]
                              if isinstance(annotate_verts, list)
                              else fr"{idx}")
                ax.text(*self.verts[idx, :], annotation, color='black')
        if show:
            plt.show()

        return ax

    # [untested/unverified]
    def translate(self,
                  vec: ArrayLike[float | int],
                  in_place: bool = True,
                  ) -> Self:
        r"""Translate the polytope by the vector `vec`. Note that this is equivelant to Minkowski addition with the singleton containing `vec`.

        Parameters
        ----------
        vec : ArrayLike of float or int
            Vector with which to translate the polytope with. The length of the vector needs to be equal to the dimension `n` of the polytope.
        in_place : bool, default=True
            Whether to apply the translation in place, or return a new polytope

        Returns
        -------
        poly : Polytope
            The polytope resulting from the translation
        
        Raises
        ------
        TypeError
            If `vec` is not an arraylike
        ValueError
            If `vec` has more then one dimension
        DimensionError
            If `vec` is not of size `(n,)`
            
        Examples
        --------
        >>> poly = pes.poly([[0, 0],
        ...                  [1, 0],
        ...                  [0, 1]])
        >>> _ = poly.translate([2, 2])
        >>> print(poly)
        Polytope in R^2
             /[[2]  [[3]  [[2] \
        conv \ [2]], [2]], [3]]/
        """
        vec = np.atleast_1d(vec_old := vec)
        if vec.dtype.kind not in 'biuf':
            raise TypeError(f"Vector `vec` should be a numerical arraylike, received '{vec_old}'")
        if vec.ndim != 1:
            raise ValueError(f"Vector `vec` should be a 1D vector, received {vec.shape=}")
        if vec.size != self.n:
            raise DimensionError(f"Vector `vec` should have size n={self.n}, received {vec.size=}")

        obj = self if in_place else self.copy()
        # TODO: Check to see if this remains minimal (or that minimalization step is required)
        if obj._vrepr is not None:
            vrepr_new = (obj.verts + vec, obj.rays)
        else:
            vrepr_new = None
        if obj._hrepr is not None:
            b_new = obj.b + obj.A @ vec
            b_eq_new = obj.b_eq + obj.A_eq @ vec
            hrepr_new = (np.column_stack([obj.A, b_new]), np.column_stack([obj.A_eq, b_eq_new]))
        else:
            hrepr_new = None
        if vrepr_new is None and hrepr_new is None:
             raise InvalidRepresentationError("Polytope is not properly initialized with either "
                                              "V-representation or H-representation")
        obj._vrepr = vrepr_new
        obj._hrepr = hrepr_new

        return obj


@overload
def poly(verts: ArrayLike,
         rays: Optional[ArrayLike] = None,
         /,
         ) -> Polytope: ...
@overload
def poly(A: ArrayLike,
         b: ArrayLike,
         A_eq: Optional[ArrayLike] = None,
         b_eq: Optional[ArrayLike] = None,
         /,
         ) -> Polytope: ...
@overload
def poly(*,
         n: int,
         ) -> Polytope: ...
@overload
def poly(*,
         verts: ArrayLike,
         rays: Optional[ArrayLike] = None,
         ) -> Polytope: ...
@overload
def poly(*,
         A: ArrayLike,
         b: ArrayLike,
         A_eq: Optional[ArrayLike] = None,
         b_eq: Optional[ArrayLike] = None,
         ) -> Polytope: ...
def poly(*args: Optional[ArrayLike],
         n: Optional[int] = None,
         verts: Optional[ArrayLike] = None,
         rays: Optional[ArrayLike] = None,
         A: Optional[ArrayLike] = None,
         b: Optional[ArrayLike] = None,
         A_eq: Optional[ArrayLike] = None,
         b_eq: Optional[ArrayLike] = None,
         ) -> Polytope:
    r"""Create a polytope from vertices, half-spaces, or dimension.

    The polytope can be constructed based on keyword arguments, or with one or two positional arguments (V-representation or H-representation, respectively). See examples section for more details.

    Parameters
    ----------
    verts : NDArray, optional
        A matrix of shape (k, n) representing k vertices in R^n (V-representation)
    rays : NDArray, optional
        A matrix of shape (k_rays, n) representing k_rays nonnegative rays in R^n (V-representation)
    A : NDArray, optional
        A matrix of shape (m, n) representing m half-spaces in R^n (H-representation)
    b : NDArray, optional
        A vector of size (m,) representing m half-spaces in R^n (H-representation)
    A_eq : NDArray, optional
        Matrix of shape (m_eq, n) defining m_eq equality constraints in H-representation (Ax = b)
    b_eq : NDArray, optional
        Vector of size (m_eq,) defining m_eq equality constraints in H-representation (Ax = b)
    n : int, optional
        Dimension of the ambient space

    Raises
    ------
    InvalidCombinationOfArguments
        If the provided arguments do not match any of the expected patterns for initialization
    TypeError
        If the types of the provided arguments are inconsistent with the expected types for initialization
    ValueError
        If the provided ambient dimension `n` is not a positive integer

    Examples
    --------
    Initialize a polytope from vertices (V-representation):
    >>> verts = [[0, 0],
    ...          [1, 0],
    ...          [0, 1]]
    >>> poly = pes.poly(verts)
    >>> print(poly)
    Polytope in R^2
         /[[0]  [[1]  [[0] \
    conv \ [0]], [0]], [1]]/

    Initialize a polytope from half-spaces (H-representation):
    >>> A = [[1, 0],
    ...      [0, 1],
    ...      [-1, 0],
    ...      [0, -1]]
    >>> b = [1, 1, 0, 0]
    >>> poly = pes.poly(A, b)
    >>> print(poly)
    Polytope in R^2
    [[ 1  0]  |    [[1]
     [ 0  1]  |     [1]
     [-1  0]  x <=  [0]
     [ 0 -1]] |     [0]]

    Initialize an empty polytope in R^2:
    >>> poly = pes.poly(n=2)
    >>> print(poly)
    Empty polytope in R^2
    [0 0] x <= [-1]
    """
    # TODO: To allow syntax like `_ = pes.poly(verts=None, rays=[1, 0, 0])`, use the sentinal syntax to check this
    kwargs = {key: value for key, value in {
        'n': n,
        'verts': verts,
        'rays': rays,
        'A': A,
        'b': b,
        'A_eq': A_eq,
        'b_eq': b_eq,
    }.items() if value is not None}
    if len(args) == 0 and len(kwargs) == 0:
        raise InvalidCombinationOfArgumentsError("No arguments provided for polytope initialization. Please refer to the documentation for valid argument combinations.")
    return Polytope(*args, **kwargs)


def poly_empty(n: int) -> Polytope:
    """Wrapper function for `Polytope._init_empty` to create an empty polytope"""
    return Polytope(n=n)


def poly_from_verts(verts: ArrayLike,
                    rays: Optional[ArrayLike] = None,
                    ) -> Polytope:
    """Wrapper function for `Polytope._init_vrepr` to create a polytope from vertices, and optionally rays"""
    return Polytope(verts=verts, rays=rays)


def poly_from_ineq(A: ArrayLike,
                   b: ArrayLike,
                   A_eq: Optional[ArrayLike] = None,
                   b_eq: Optional[ArrayLike] = None,
                   ) -> Polytope:
    """Wrapper function for `Polytope._init_hrepr` to create a polytope from inequalities, and optionally equalities"""
    return Polytope(A=A, b=b, A_eq=A_eq, b_eq=b_eq)


def poly_ambient(n: int) -> Polytope:
    r"""Create a polytope spanning the entire ambient space R^n.

    Parameters
    ----------
    n : int, optional
        Dimension of the ambient space

    Raises
    ------
    TypeError
        If the types of the provided arguments are inconsistent with the expected types for initialization
    ValueError
        If the provided ambient dimension `n` is not a positive integer

    Examples
    --------
    Initialize an ambient polytope in R^3:
    >>> poly = pes.poly_ambient(n=3)
    >>> print(poly)
    Unbounded polytope in R^3
    No constraints on x

    Plotting the vertex representation reveals the canonical form for the rays:
    >>> poly = pes.poly_ambient(n=10)
    >>> print(f"{poly:v~2}")
           /[[1.]  [[0.]       [[0.]  [[-1.] \
           | [0.]   [1.]        [0.]   [-1.] |
    nonneg < ...  , ...  , ..., ...  , ...   >
           | [0.]   [0.]        [0.]   [-1.] |
           \ [0.]]  [0.]]       [1.]]  [-1.]]/
    """
    polytope = Polytope()
    polytope._init_ambient(n)  # pylint: disable=protected-access
    return polytope


def poly_from_bounds(lb: ArrayLike | EllipsisType,
                     ub: ArrayLike,
                     ) -> Polytope:
    """Create a polytope from upper and lower bounds on each coordinate.

    Parameters
    ----------
    lb : ArrayLike or ...
        Lower bound of each coordinate. Use `-np.inf` or `float('-inf')` for an unbounded lower bound on a coordinate. Pass an empty array `[]` to leave all lower bounds unbounded, or `...` to create symmetric bounds around zero derived from `ub`.
    ub : ArrayLike
        Upper bound of each coordinate. Use `np.inf` or `float('inf')` for an unbounded upper bound on a coordinate. Pass an empty array `[]` to leave all upper bounds unbounded.

    Returns
    -------
    Polytope
        A polytope with V- and H-representations set analytically.
        Returns an empty polytope if the bounds are infeasible.

    Raises
    ------
    ValueError
        If bounds are not 1-D arrays of equal length, contain NaN values, are otherwise malformed, or if `...` is provided for `lb` and not all values of `ub` are non-negative.

    Examples
    --------
    >>> poly = pes.poly_from_bounds([1, 2, -3], [2, 2, 0])
    >>> print(poly)
    Lower dimensional polytope in R^3
    [[ 1.  0.  0.]  |    [[ 2.]
     [ 0.  0.  1.]  |     [ 0.]
     [-1.  0.  0.]  x <=  [-1.]
     [ 0.  0. -1.]] |     [ 3.]],
    and
     [0. 1. 0.]  x ==  [2.] 

    Create an unbounded polytope.
    >>> poly = pes.poly_from_bounds([], [1, float('inf')])
    >>> print(poly)
    Unbounded polytope in R^2
    [1. 0.] x <= [1.]

    Create symmetric bounds around zero.
    >>> poly = pes.poly_from_bounds(..., [1, 2])
    >>> print(poly)
    Polytope in R^2
    [[ 1.  0.]  |    [[1.]
     [ 0.  1.]  |     [2.]
     [-1.  0.]  x <=  [1.]
     [ 0. -1.]] |     [2.]]
    """
    return Polytope.from_bounds(lb, ub)


# [untested/unverified]
def poly_from_norm(n: int,
                   bound: float,
                   ord: Literal[1, 'inf'] = 1,
                   ) -> Polytope:
    """Create a polytope based on a 1-norm of inf-norm bound.

    Parameters
    ----------
    n : int
        Ambient dimension of the polytope
    bound : float
        Upper bound on the norm for the polytope
    ord : 1 or 'inf', default=1
        Which norm to use, where the 1-norm denotes the sum over the absolute values, and the inf-norm denotes the maximum over the absolute values

    Returns
    -------
    poly : Polytope
        A polytope with V- and H-representations set analytically

    Raises
    ------
    ValueError
        If bound is not non-negative, is NaN, is otherwise malformed, or is `ord` is not either 1 or `'inf'`

    Examples
    --------
    >>> poly = pes.poly_from_norm(2, 2.5)
    >>> print(poly)
    Polytope in R^2
    [[-1. -1.]  |    [[2.5]
     [-1.  1.]  |     [2.5]
     [ 1. -1.]  x <=  [2.5]
     [ 1.  1.]] |     [2.5]]

    >>> poly = pes.poly_from_norm(3, 10, 'inf')
    >>> print(poly)
    Polytope in R^3
    [[ 1.  0.  0.]  |    [[10.]
     [ 0.  1.  0.]  |     [10.]
     [ 0.  0.  1.]  |     [10.]
     [-1.  0.  0.]  |     [10.]
     [ 0. -1.  0.]  x <=  [10.]
     [ 0.  0. -1.]] |     [10.]]
    """
    return Polytope.from_norm(n, bound, ord)


def poly_from_point(point: ArrayLike) -> Polytope:
    """Create a singleton polytope containing the given point.

    Parameters
    ----------
    point : ArrayLike
        A point/vector in R^n.

    Returns
    -------
    Polytope
        A polytope that is a singleton containing the given point.

    Raises
    ------
    ValueError
        If the input point is not a 1D array or contains NaN or infinite values

    Examples
    --------
    >>> poly = pes.poly_from_point([1, 2, 3])
    >>> print(poly)
    Singleton polytope in R^3
    [[1. 0. 0.]  |    [[1.]
     [0. 1. 0.]  x ==  [2.]
     [0. 0. 1.]] |     [3.]]
    """
    return Polytope.from_point(point)


# pylint: disable=protected-access
def poly_from_name(name: Literal['triangle',
                                 'square',
                                 'pentagon',
                                 'hexagon',
                                 'heptagon',
                                 'octagon',
                                 'tetrahedron',
                                 'simplex',
                                 'cube',
                                 'octahedron',
                                 'dodecahedron',
                                 'icosahedron',
                                 'house',
                                 'pyramid'],
                   ) -> Polytope:
    """Create a polytope from a libary based on a provided name.

    Parameters
    ----------
    name: str
        Name of the polytope in the libary to be created. Options are:
        - 'house' (2D)
        - 'pyramid' (3D)

    Returns
    -------
    poly : Polytope
        The resulting polytope in both V-representaion and H-representation

    Raises
    ------
    ValueError
        If the provided `name` is not recognized
    """
    match name:
        case 'triangle':
            raise NotImplementedError("This shape is not yet implemented")
        case 'square':
            raise NotImplementedError("This shape is not yet implemented")
        case 'pentagon':
            raise NotImplementedError("This shape is not yet implemented")
        case 'hexagon':
            raise NotImplementedError("This shape is not yet implemented")
        case 'heptagon':
            raise NotImplementedError("This shape is not yet implemented")
        case 'octagon':
            raise NotImplementedError("This shape is not yet implemented")
        case 'tetrahedron':
            raise NotImplementedError("This shape is not yet implemented")
        case 'simplex':
            raise NotImplementedError("This shape is not yet implemented")
        case 'cube':
            raise NotImplementedError("This shape is not yet implemented")
        case 'octahedron':
            raise NotImplementedError("This shape is not yet implemented")
        case 'dodecahedron':
            raise NotImplementedError("This shape is not yet implemented")
        case 'icosahedron':
            raise NotImplementedError("This shape is not yet implemented")
        case 'house':
            n = 2
            verts = np.array([[  0,   0],
                              [  0,   1],
                              [  1,   0],
                              [  1,   1],
                              [0.5, 1.5]])
            A = np.array([[              0.0,             -1.0],  # Bottom: y >= 0
                          [             -1.0,              0.0],  # Left:   x >= 0
                          [-1.0 / np.sqrt(2), 1.0 / np.sqrt(2)],  # Top-Left roof slant
                          [              1.0,              0.0],  # Right:  x <= 1
                          [ 1.0 / np.sqrt(2), 1.0 / np.sqrt(2)]])  # Top-Right roof slant
            b = np.array([0, 0, 1 / np.sqrt(2), 1, np.sqrt(2)])
            is_empty = False
            is_degen = False
            is_bounded = True
            is_full_dim = True
            is_pointed = True
            is_singleton = False
            dim = 2
            vol = 1.25
            diam = float(np.linalg.norm(verts[0] - verts[4], ord=2))
            width = 1
            chebcr = (np.array([0.5, 0.5]), 0.5)
        case 'pyramid':
            n = 3
            verts = np.array([[  0,   0,  0],
                              [  0,   1,  0],
                              [  1,   0,  0],
                              [  1,   1,  0],
                              [0.5, 0.5,  1]])
            A = np.array([[ 0,  0, -1],  # Base: z >= 0
                          [-2,  0,  1],  # Left slant: -2x + z <= 0
                          [ 0, -2,  1],  # Front slant: -2y + z <= 0
                          [ 2,  0,  1],  # Right slant: 2x + z <= 2
                          [ 0,  2,  1]   # Back slant: 2y + z <= 2
                          ])
            b = np.array([0, 0, 0, 2, 2])
            is_empty = False
            is_degen = False
            is_bounded = True
            is_full_dim = True
            is_pointed = True
            is_singleton = False
            dim = 3
            vol = 1 / 3
            diam = float(np.linalg.norm(verts[0] - verts[3], ord=2))
            width = 1
            chebcr = (np.array([0.5, 0.5, 0.25]), 0.75)
        case _:
            raise ValueError(f"Unrecognized name '{name}'")

    polytope = poly(verts)
    polytope._hrepr = (np.column_stack((A, b)), np.empty((0, n + 1)))
    polytope._is_empty = is_empty
    polytope._is_degen = is_degen
    polytope._is_bounded = is_bounded
    polytope._is_full_dim = is_full_dim
    polytope._is_pointed = is_pointed
    polytope._is_singleton = is_singleton
    polytope._dim = dim
    polytope._vol = vol
    polytope._diam = diam
    polytope._width = width
    polytope._chebcr = chebcr

    return polytope
