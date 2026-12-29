// With the default druntime test mode, main runs only if no tests ran.
module legacy_ldc_main;

version (unittest) {} else static assert(0, "Expected D unit tests to be enabled");
version (mir_stat_test) {} else static assert(0, "Expected the mir-stat library test suite");

int main()
{
    import std.stdio : stderr;
    stderr.writeln("No library unit tests ran");
    return 1;
}
