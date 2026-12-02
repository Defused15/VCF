def main(parser, logging, CoDec):
    #parser.description = __doc__
    # All the modules have been imported: now the help (-h) shows the
    # arguments of all of them (see parser.py).
    if hasattr(parser, "enable_help"):
        parser.enable_help()
    args, unknown = parser.parse_known_args()
    #args = parser.parse_args()
    #print("main", args) # Be careful, you cannot use logging here, because logging is configured below!

    if args.debug:
        #FORMAT = "%(asctime)s p%(process)s {%(pathname)s:%(lineno)d} %(levelname)s - %(message)s"
        FORMAT = "(%(levelname)s) %(module)s %(funcName)s %(lineno)d: %(message)s"
        logging.basicConfig(format=FORMAT, level=logging.DEBUG)
    else:
        FORMAT = "(%(levelname)s) %(module)s: %(message)s"
        logging.basicConfig(format=FORMAT, level=logging.INFO)

    logging.info(f"{args}")

    # All the modules of the chain have been imported, so any argument
    # still unknown has not been used by any of them (for example, a
    # mistyped option, or an option of a module that is not in the
    # chain). Before, these arguments were silently ignored.
    if unknown:
        logging.warning(f"Unrecognized arguments (ignored): {' '.join(unknown)}")

    # If parameters "encode" of "decode" are undefined, the following
    # block causes an AttributeError exception.
    #try:
    #    logging.info(f"input = {args.original}")
    #    logging.info(f"output = {args.encoded}")
    #except AttributeError:
    #    logging.error("Sorry, you must specify 'encode' or 'decode'")
    #    quit()

    # Create an encoder or a decoder, depending on the first
    # parameter.
    codec = CoDec(args)

    # Run the encoder or the decoder
    #BPP, RMSE = args.func(codec)
    #logging.info(f"BPP = {BPP} bits/pixel")
    #logging.info(f"RMSE = {RMSE}")
    #logging.info(f"rate = {args.func(codec)}")

    args.func(codec)
    codec.bye()
