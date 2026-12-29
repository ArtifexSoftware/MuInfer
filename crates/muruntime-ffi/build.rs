fn main() {
    println!("cargo::rustc-check-cfg=cfg(mr_avx2)");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && std::env::var_os("CARGO_FEATURE_PORTABLE").is_none()
    {
        println!("cargo::rustc-cfg=mr_avx2");
    }
}
