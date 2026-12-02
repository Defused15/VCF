'''Parsing of the command line arguments.'''
import sys
import argparse

# Each module adds its arguments to these parsers when it is imported,
# and calls parser.parse_known_args() to know which module to import
# next (for example, 2D-DCT reads -t to import YCoCg, that reads -a to
# import deadzone, ...). If the help (-h) were processed in those
# calls, it would only show the arguments of the modules imported so
# far. Therefore, the help of the subcommands (encode -h, decode -h)
# is only processed by main.main(), when all the modules of the chain
# have been imported (see enable_help()).
_help_enabled = False
_HELP = ("-h", "--help")
_SUBCOMMANDS = ("encode", "decode")

def int_or_str(text):
    '''If text represents an integer, returns an integer.'''
    try:
        return int(text)
    except ValueError:
        return text

def int_or_float(text):
    '''Positive number: an integer if text represents an integer
    (for example, "32"), and a float otherwise (for example, "2.5").'''
    try:
        value = int(text)
    except ValueError:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid number: '{text}'")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0: '{text}'")
    return value

def positive_int(text):
    '''Integer > 0.'''
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: '{text}'")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be an integer > 0: '{text}'")
    return value

def odd_positive_int(text):
    '''Odd integer > 0 (for example, the size of a filter kernel).'''
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: '{text}'")
    if value <= 0 or value % 2 == 0:
        raise argparse.ArgumentTypeError(f"must be an odd integer > 0: '{text}'")
    return value

def encode(codec):
    return codec.encode()

def decode(codec):
    return codec.decode()

class CustomArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        # We use *args and **kwargs to catch everything (including 'color')
        # and pass it straight to the original ArgumentParser
        super().__init__(*args, **kwargs)

    def enable_help(self):
        '''Called by main.main() before the last parsing.'''
        global _help_enabled
        _help_enabled = True

    def parse_known_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]
        if not _help_enabled:
            # Postpone the help of the subcommands. The help of the
            # top-level parser (-h before encode/decode) does not depend
            # on the modules, and it is shown as usual.
            sub = next((i for i, a in enumerate(args) if a in _SUBCOMMANDS), None)
            if sub is not None:
                args = list(args[:sub + 1]) + [a for a in args[sub + 1:] if a not in _HELP]
        # The parser is created with exit_on_error=False, so a wrong
        # subcommand (for example, "encod") raised an ArgumentError
        # with a traceback. Show the usage error instead.
        try:
            namespace, extras = super().parse_known_args(args, namespace)
        except argparse.ArgumentError as e:
            self.error(str(e))
        # Only the top-level parser has subparsers. Without subcommand,
        # the modules failed later with an AttributeError (for example,
        # 'Namespace' object has no attribute 'color_transform').
        if self._subparsers is not None and getattr(namespace, "subparser_name", None) is None:
            self.error("you must specify a subcommand: encode or decode")
        return namespace, extras

    def exit(self, status=0, message=None):
        if message:
            self._print_message(message, None)
        exit(status)

class CustomArgumentParser_deleteme(argparse.ArgumentParser):
    def __init__(self,
                 prog=None,
                 usage=None,
                 description=None,
                 epilog=None,
                 parents=[],
                 formatter_class=argparse.HelpFormatter,
                 prefix_chars='-',
                 fromfile_prefix_chars=None,
                 argument_default=None,
                 conflict_handler='error',
                 add_help=True,
                 allow_abbrev=True,
                 exit_on_error=True):
        #print(description)
        super().__init__(prog,
                         usage,
                         description,
                         epilog,
                         parents,
                         formatter_class,
                         prefix_chars,
                         fromfile_prefix_chars,
                         argument_default,
                         conflict_handler,
                         add_help,
                         allow_abbrev,
                         exit_on_error)
    def exit(self, status=0, message=None):
        if message:
            self._print_message(message, None)
        #print(self.description)
        #print(__doc__)
        #self.print_help()
        #print("\nThis help only shows information about the top-level parameters.\nTo get information about lower-level parameters, use:\n\"python lower-level_module.py {encode|decode} -h\".\nSee docs/README.md to discover the available modules and their usage level.")
        exit(status)

# The description shown by -h is the first line of the docstring of
# the program being run (before, each module wrote its docstring in
# /tmp/description.txt before importing this module).
import __main__
description = (getattr(__main__, "__doc__", None) or "").strip().split("\n")[0] or None
        
#def create_parser(description):
# Main parameter of the arguments parser: "encode" or "decode"
parser = CustomArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                              exit_on_error=False,
                              description=description,
                              epilog='Use "%(prog)s encode -h" or "%(prog)s decode -h" to see the options of the encoder or the decoder. They depend on the selected modules: for example, "%(prog)s encode -a LloydMax -h" also shows the options of LloydMax.')
parser.add_argument("-g", "--debug", action="store_true", help=f"Output debug information")
subparser = parser.add_subparsers(help="You must specify one of the following subcommands:", dest="subparser_name")
parser_encode = subparser.add_parser("encode", help="Compress data")
parser_decode = subparser.add_parser("decode", help="Uncompress data")
parser_encode.set_defaults(func=encode)
parser_decode.set_defaults(func=decode)
#    return parser, parser_encode, parser_decode
