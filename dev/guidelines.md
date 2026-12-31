# Style guide

We mostly follow the PEP 8 style guide (see https://peps.python.org/pep-0008/), with some deviations and additions where the style guide remain ambiguous.

## Coding

- We discern two types of strings, purely from an interpretation standpoint (no functional difference):
    - **Single quotes** `'<...>'`, which define machine-readable strings. These should follow ASCII and normal Python variable conventions (lower case, underscore, no spaces; the content should be a valid variable name).
        - Always use `_`  rather then dash `-` in single quote strings (i.e., use `'hit_and_run'` , avoid `'hit-and-run'`). This is because double-clicking will select the entire 'word' in the first case, but not in the second case (only the single word between the hyphens).

            | Use | Avoid | Reason |
            | --- | ----- | ------ |
            | `'hit_and_run'` | `'hit-and-run'` | Editors select the complete name on double-click |

    - **Double quotes** `"x ∈ ℝⁿ, 🪩"`, which are human-interpretable strings, and follow UTF8 encoding. These include docstrings.
- Side-effects must be noted. Importantly, side effects are allowed to add information, but **never** remove it.
    - Examples: Calling `self.hrepr` or equivalents if that is needed for a computation, or `self.is_empty` (note that these have the side effect of storing the result)
    - Avoid: Calling `self.minimal(which_repr='vrepr')`, as this loses information about interior points which might have been important to the user.
- Space separate by a `_` character (note: this is in line with PEP 8, but sometimes constradictory, e.g., `truediv` should be `true_div`).

| Use | Avoid | Reason |
| --- | ----- | ------ |
| `mink_sum` | `minksum` | Separate words should be spaced by a `_` |
| `vrepr` | `v_repr` | Single character abbreviations should not be isolated |

    - Example: `mink_sum`
    - Exceptions:
        - When the abbreviation is a single letter, it should be directly glued to the word, so `get_lbound`, not `get_l_bound`
            - **Exceptions**:
                - When the index itself is numeric, so `k_6` instead of `k_6`, or `k_i` (not `ki` or `k6`)
        - A hyphen `-` should not be replaced by a `_`, so `vrepr` instead of `v_repr`
- Private methods/function `_<...>` should be at the bottom of a class/module.
- The first letter of Exceptions messages should be capitalized, and if the exception is a single line, no period should end it (same as single-line docstrings). Multi-sentence exceptions should follow standard punctuation.

| Use | Avoid | Reason |
| --- | ----- | ------ |
| `ValueError: Invalid argument provided` | `ValueError: invalid argument provided` | First letter after `:` should be capitalized |
| `DimensionError: Dimensions should be smaller or equal to 3` | `DimensionError: Dimensions should be smaller or equal to 3.` | Single sentence should not be followed by a period (consistent with single-line docstring) |
| `TypeError: Incorrect type provided. Please refer to the documentation for valid types.` | `TypeError: Incorrect type provided. Please refer to the documentation for valid types` | Multi-sentence exceptions should have a period after every sentence |

- The following three defaults/sentinels have the following meaning in this code base:
    - Use `None` to signal that a value is "Not defined" (and therefore might use a 'fixed' default), meaning a. It was not provided by the user, or b. It has not been computed (yet)
    - Use `...` to signal that a value is "Not specified" (and there its value needs to be derived from context)
    - Use `[]` (specifically, any array-like of size `(0,)`) to signal that we mean an 'empty' array, of which the size we don't explicitly determine, but which should be derived from context

| Use | Avoid | Reason |
| --- | ----- | ------ |
| `algo_options(rtol=None)` | ~ | To signal that the parameter `rtol` is not actually provided by the user, so `None` should be its default |
| `pes.poly_from_bounds(..., [1, 2])` | ~ | The `lb` are derived from `ub` |
| `pes.poly_from_bounds([], [1, 2])` | ~ | The `lb` are 'empty', meaning no lower bounds (-inf for all coordinates) |
| `pes.poly(verts=[], rays=[[0, 1], [1, 2]])` | ~ | The `[]` signals that `verts` is empty, and later should be converted to an empty array of size `(0, 2)` |
| `pes.poly(verts=[[0, 1], [1, 2]], n=None)` | ~ | The parameter `n` is not provided by the user, so `None` should be its default |

### Type hints

- Type hints should be used in the following places:
    - **Function arguments** `func(a: int, b: bool)`.
    - **Function return arguments** `func(...) -> tuple[list[int], str]`
    - **Object attributes** `self.dim: int = ...` (within the `__init__` method)
- The idioms `a: Optional[ArrayLike] = None` and `a: ArrayLike | None = None` are functionally equivalent but denote two different semantics:
    - `a: Optional[ArrayLike] = None` denotes that the variable `a` within the function/method/class will be inferred and converted to an `ArrayLike`.
    - `a: ArrayLike | None = None` denotes that the variable `a`, if not provided, will actually remain `None`, which in and of itself is a valid value for this computation.
- For optional arguments, we use the following formatting (note the spaces around the `=` operator): `a: bool = True` (NOT: `a: bool=True`).

### Formatting

- For multi-line function argument definitions, we solely use the following definitions (note the indentation and trailing commas):

**Use**
``` py
def some_func(a: ArrayLike[int],
              var_1: bool,
              show: bool = True,
              ) -> tuple[int, bool]:
    ...
```

**Avoid**
``` py
def some_func(
    a: ArrayLike[int],
    var_1: bool,
    show: bool = True,
) -> tuple[int, bool]:
    ...
```
- For aligning NumPy arrays in code, use extra spaces and linebreaks to provide the most human-readable result:

**Use**
``` py
a = np.array([[-1.2, 1, 0   ],
              [ 1  , 2, 0.99]])
```

**Avoid**
``` py
a = np.array([[-1.2, 1, 0], [1, 2, 0.99]])
```

### Class methods

Use the following ordering for class methods:

1. `__init__` method
2. All `@properties` in alphabetical order.
    - The exception to alphabetical order should be logical grouping, so `A`, `b`, `m`, `A_eq`, `b_eq`, `m_eq` is a good reason to break alphabetical order.
3. `__array_ufunc___ = None`
4. All dunder methods `__<...>__` in alphabetical order.
    - The exception to alphabetical order should be logical grouping, so `__add__`, `__radd__`, `__iadd__` and `__str__`, `__repr__`, `__format__` is a good reason to break alphabetical order.
5. All public methods in alphabetical order.
6. All private methods in alphabetical order.

## Naming conventions

- We omit the prefix 'hyper' (e.g., hyperellipsoid) when referring to higher dimensional counterparts of 2D/3D convex regions.
- The following names are 'protected' (and should only be used appropriately):
    - Attributes named `.is_<cond>` should return a `bool`.
    - Method `.to_<class>` should return an instance of that class.
    - Method `.from_<Any>` or `<class>_from_<Any>`  should build an class instance from this object.

### Abbreviations

- Do not abbreviate words that are 3 charters long or less.
- Preferably, do not abbreviate words when they are 4-6  characters long. This is a pleasant word size.
- When words are 7 or 8 characters long, abbreviations are preferred.
- When words are more then 8 characters long, they need to be abbreviated unless there is ample reason not to.
- When abbreviating, one should abbreviate at minimum 2, preferably 3 or more letters.
    - Examples: `convex -> conv`, `intersection -> intsect`
- Abbreviations should be 3 or 4 characters long, preferably.
    - Examples: `minimal -> min`, `ellipsoid -> ellps`
- Abbreviations and acronyms should be lowercase.
    - Example: `calc_msre`
- When choosing how to abbreviate words, always choose the most common/straightforward abbreviation (as, e.g., found on Google). So `config -> cfg`.

## Docstrings

- All public functions, methods, and classes should have docstrings.
- Names of methods and functions should be short, and possible abbreviated: the docstring should explain what the abbreviation stands for, and explain its functionality.
- We discern two types of function/method docstrings: short docstrings (single line, no punctuation) and long docstrings.
- Short docstrings are a single sentence and should not be ended with a period (similar to figure captions in scientific papers).
    - Example: ``"""Multiply the numbers `a` and `b`"""``
    - Wrong: ``"""Concatenate two strings. If one of the strings is empty, raises and error."""``
- The documentation should be written in present tense, in an active form.
    - Example: ``"""Return the larger of the two sets `A` and `B`"""``
    - Wrong: ``"""Calculates the area, and return the devisor"""`` (note: 'Calculates' should be 'Calculate')
- Long docstring should follow the NumPy docstring style guide (see https://numpydoc.readthedocs.io/en/latest/format.html)
    - The exception is an additional section `Side effects`, which should list all side effects a method/property call has. Examples:
```
    Notes
    -----
    *Side effects*
    - `self.is_empty` : Checks whether the polytope is empty (or computes and stores this when not determined prior)
    - `self.is_singleton` : If `n` is 1, checks whether the polytope is a singleton (or computes and stores this when not determined prior)
```
- Adding an `Examples` section to docstrings is very important, which should add a self-contained 1-3 line examples, up to three different examples.

## Tests

- For unit tests, we have the `tests/numpes/` directory, and all subdirectories should follow the same structure are the `numpes` package.
- The tests in each module are organized by classes as follows (note also the mandatory docstrings):

``` py
class Test<func_name>:
    """Tests for the `pes.<subpackage>.<function/class>.<method>` <method/function/class>"""

    def test_<struct>_<descriptive_name>(...):
        """Test if two polytopes of the same dimension can be added"""
        ...
```

- There are three different (optional) structs we use:
    - `params`, to denote that we use `@parameterize` for the test function
    - `rand`, to denote that we use random inputs (using `@given`)
    - `arch`, to denote that we are testing on known archetypes
- If a tests also relies on a working implementation of another function/method in `numpes`, we use the `.coupled` decorator:

``` py
@pytest.mark.coupled('pes.Polytope.__repr__')
```

- When test require a certain optional install (e.g., `numpes[cdd]`), we should still check if a tests raises an import error when not installed:

``` py
@requires(
    'cdd',
    ImportError,
    "The package 'pycddlib' is not installed. Please install it to enable converting from H-representation to V-representation.",
) 
```
