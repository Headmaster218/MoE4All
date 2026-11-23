fn main() {
    println!("cargo:rerun-if-changed=src/native_guard.cpp");
    println!("cargo:rerun-if-changed=native/ggml-b12549.h");
    println!("cargo:rerun-if-changed=native/ggml-b12549-graph.h");
    let mut build = cc::Build::new();
    build.cpp(true).file("src/native_guard.cpp");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        build.flag("/EHsc");
    } else {
        build.flag("-fexceptions");
    }
    build.compile("infr_npu_guard");
}
