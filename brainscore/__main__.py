"""``python -m brainscore``: the commands of the package. Each one gives its own help with ``--help``."""
import sys

__all__ = []

COMMANDS = {
    'python -m brainscore.doctor': 'check this environment: versions, imports and local data',
    'python -m brainscore.new <kind> <identifier>': 'make a model, benchmark, metric, data set, tool or capability from its template',
    'python -m brainscore.lint [folder ...]': 'read the source of a plugin folder and name what breaks a rule',
    'python -m brainscore.data [data identifier]': 'list the data identifiers, or say how to build one',
    'python -m brainscore.data package <data identifier>': 'build the files of a data identifier from its source',
}


def main(argv=None) -> int:
    """Print the commands; an argument that is not a request for help is refused with the same list, exit 2."""
    asked = list(sys.argv[1:] if argv is None else argv)
    width = max(map(len, COMMANDS))
    text = '\n'.join(['Commands (add --help to one for its arguments):', '',
                      *(f'  {command.ljust(width)}  {what}' for command, what in COMMANDS.items()), '',
                      'In Python: brainscore.score(model, benchmark), brainscore.list_models(), brainscore.list_benchmarks().',
                      'The first page: docs/guides/score_a_model.md.'])
    if asked and asked[0] not in ('-h', '--help'):
        print(f"python -m brainscore takes no argument {asked[0]!r}.\n{text}", file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
