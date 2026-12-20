# How code in this package is written

Each rule below is true of the code today. A rule names the test that keeps it, or says that the test is still absent. The rules for a plugin folder are in [Rules that the code cites](rules.md); the linter checks them. The rules that the code does not follow yet are in [Not yet true](#not-yet-true).

## Where code goes

- `brainscore/__init__.py` holds the public names, the registries, the loaders and `score`, and starts with a [map of the package](../../brainscore/__init__.py). A reader finds each entry point in one file. Test: `tests/test_package/test_responsibility_owners.py` (R20) for the registries; for the rest, no test yet: proposed test "each function of `__init__.py` with no `_` is in `__all__`, and the file defines no class".
- A module that a user does not import starts with `_`. A name is public only when a person put it on the public list. Test: `tests/test_package/test_public_surface.py` (a module with no `_` adds its `__all__` to the frozen `public_surface.txt`).
- A library module never imports a plugin folder. The library must work when a plugin is absent or broken. Test: `tests/test_package/test_import_hygiene.py::test_no_library_module_imports_a_plugin_folder` (two listed exceptions; the list only gets shorter).
- Library modules do not import each other in a circle. A cycle makes the result depend on which module loads first. Test: `tests/test_package/test_import_hygiene.py::test_library_modules_import_each_other_without_a_cycle`.
- A heavy import (`torch`, `transformers`) is inside the function that needs it. `import brainscore` and each listing then take seconds and no GPU library. Test: `tests/test_package/test_import_hygiene.py::test_import_brainscore_does_not_load_heavy_deps`; the linter (`11.4 heavy`) for a registration.
- One place owns each responsibility (the channel match, the N/A score, the hooks on a network, the cache key). Two owners give two answers. Test: `tests/test_package/test_responsibility_owners.py`.
- A plugin imports a shared part from its public home, and a benchmark reads its data through `load_dataset`. Plugins then do not break when a private module moves. Tests: `tests/test_package/test_public_homes.py`, `tests/test_package/test_data_boundaries.py`, the linter (`G5`).
- `VoxelBenchmark` is the canonical class for a benchmark of many units. A benchmark whose steps do not fit it keeps its own class and states the same [table of the units](scores.md#the-table-of-the-units) (`unit_scores`); today `Algonauts2025` and `LeBel2023Encoding` have their own class. Test: `tests/test_benchmarks/test_unit_scores.py`.

## Functions and arguments

- A step of a long function becomes a named private function, and the order of the checks and of the errors stays. A caller that depends on which error comes first is not broken. No test yet: proposed test "a frozen table of the first error for each wrong input of `BrainScoreModel.__init__` and `score`".
- A helper is a plain function. It becomes a class only when state must live between calls, and then the state is one private record that the owner clears (`_RunState` of `VoxelBenchmark`). A plain function has no hidden state to reset. No test yet: proposed test "no method of the library assigns a new attribute to `self` outside `__init__`".
- A statement about one function of a plugin is a decorator or a wrapper on that function (`responds_in`, `declares`), not a new argument of a library class. The statement stays beside the code it describes, and the class keeps its argument list. No test yet: proposed test "the argument lists of `BrainScoreModel` and `Subject` are frozen in a file under `tests/`".
- A new argument is optional and by keyword, and its default keeps each present call equal. Existing scores then do not move. Test: the test of the feature compares a score built with and without the argument, bit for bit (example: `tests/test_benchmarks/test_voxel_direct.py` for `direct=`).
- An ability of a subject is read from a declaration, never from `hasattr`, a class check, a signature or a private attribute. A declaration is true by wiring; a guess is not. Tests: the linter (`2.2`, `E3`), `tests/test_model/test_private_model_imports.py`.

## Errors

- An error says what is wrong and the next step: the command to run, the line to write, or the near names. The user does not need the source to continue. Tests: `tests/test_package/test_load_error_types.py`, `tests/test_package/test_listing_and_load_errors.py`, `tests/test_tools/test_not_found_messages.py`.
- A wrong input is refused as early as the code can know it; it never gives a silent or partial result. A refused run costs seconds, and a wrong score costs trust. Tests: each refusal has a test that fails without it (example: `tests/test_package/test_response_stimulus_ids.py`).
- A list of permitted exceptions in a test only gets shorter. A new exception is a fault to repair. Test: `tests/test_package/test_frozen_lists.py`.

## What a change keeps

- Code with no `_VERSION` is part of an activation cache key: the files of a model plugin folder, the shared model modules `models/_*.py`, the classes of vision, and each preprocessing function or hook ([Activation caching](caching.md)). It is not edited for style: a comment, a docstring or a change of format keeps the key, but any other edit changes it, and every stored activation of that code is computed again. A class with `_VERSION` (the four wrappers in `model_helpers/`) keeps its key after a refactor whose reference cases pass. Tests: `tests/test_model_helpers/test_wrapper_cache_guard.py`, `tests/test_model_helpers/test_extraction_fingerprints.py` in part; no test yet for the whole set: proposed test "a frozen key for each registered model, in a file under `tests/`".
- A refactor does not change the tests or the expected values of a benchmark; when a file moves, only its import lines change. The old values are the proof that the score did not move. Test: `tests/test_package/test_reference_scores.py` and the score regression (`tools/score_regression.py`); no test yet for the diff itself: proposed check "CI fails a `refactor` commit that changes a `test.py` of a benchmark outside import lines".
- A frozen reference of a test is a file under `tests/`; a test never reads the Git history. A test must run from a source archive. No test yet: proposed test "no test file calls `git`".
- A docstring says what a thing is and what it returns; the manual is in `docs/`. One place for each fact. No test yet: proposed test "a docstring of a public name has 60 lines or fewer".
- The package holds no output of a check (figures, reports) and no code for an earlier state of the package. Test: `tests/test_package/test_no_generated_outputs.py` for outputs; none for the second part.

## Not yet true

These rules are the aim, but the code does not follow them today, so the lists above do not hold them. A library module is a module of `brainscore/` outside the plugin folders, as `test_import_hygiene.py` reads it; no test keeps these counts yet.

- No function is longer than 100 lines: 11 library functions are, `score` among them (162 lines), with `build_api_policy`, `build_act_policy` and `temporal_bin`.
- A cheap import is at the top of its module: 424 imports are still inside functions of library modules. Not each one is heavy, optional or a guard against a cycle.
- No module reads a private attribute of `BrainScoreModel`: 8 modules do, the seven parts in `brainscore/_model/` and `brainscore/capabilities/built_in.py`.
