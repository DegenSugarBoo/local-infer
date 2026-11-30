const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    exe_mod.addIncludePath(b.path("src"));
    exe_mod.addCSourceFile(.{
        .file = b.path("src/metal_shim.m"),
        .flags = &.{"-fno-objc-arc"},
        .language = .objective_c,
    });
    exe_mod.linkFramework("Metal", .{});
    exe_mod.linkFramework("Foundation", .{});
    exe_mod.linkFramework("CoreML", .{});
    exe_mod.addCSourceFile(.{ .file = b.path("src/ane_shim.m"), .flags = &.{"-fno-objc-arc"}, .language = .objective_c });

    const exe = b.addExecutable(.{
        .name = "local-infer",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run local-infer");
    run_step.dependOn(&run_cmd.step);

    const tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    tests.root_module.addIncludePath(b.path("src"));
    tests.root_module.addCSourceFile(.{
        .file = b.path("src/metal_shim.m"),
        .flags = &.{"-fno-objc-arc"},
        .language = .objective_c,
    });
    tests.root_module.linkFramework("Metal", .{});
    tests.root_module.linkFramework("Foundation", .{});
    tests.root_module.linkFramework("CoreML", .{});
    tests.root_module.addCSourceFile(.{ .file = b.path("src/ane_shim.m"), .flags = &.{"-fno-objc-arc"}, .language = .objective_c });

    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_tests.step);
}
