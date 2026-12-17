use barehand::providers::client::{RootSource, build_client_with_diagnostics};

/// Hidden diagnostic (not in `--help`): `barehand __tls-check [URL]` makes one
/// HTTPS GET and prints which root store was used. Exits 0 on any HTTP response.
const TLS_CHECK_ARG: &str = "__tls-check";
const TLS_CHECK_DEFAULT_URL: &str = "https://example.com/";

fn tls_check(url: &str) -> i32 {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("tls-check: runtime error: {e}");
            return 2;
        }
    };
    if !url.to_ascii_lowercase().starts_with("https://") {
        eprintln!("tls-check: URL must use https:// (got {url})");
        return 2;
    }
    rt.block_on(async {
        let (client, diag) = match build_client_with_diagnostics(url) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("tls-check: client build error: {e}");
                return 2;
            }
        };
        let roots = match diag.source {
            RootSource::Native => "native",
            RootSource::WebpkiFallback => "webpki-roots",
        };
        println!("roots={roots} native_errors={}", diag.native_errors);
        match client
            .get(url)
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .await
        {
            Ok(resp) => {
                println!("status={}", resp.status().as_u16());
                0
            }
            Err(e) => {
                println!(
                    "error_kind={}",
                    if e.is_connect() {
                        "connect"
                    } else if e.is_timeout() {
                        "timeout"
                    } else {
                        "other"
                    }
                );
                println!("error={e:?}");
                1
            }
        }
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() == Some(TLS_CHECK_ARG) {
        let url = args.next().unwrap_or_else(|| TLS_CHECK_DEFAULT_URL.into());
        std::process::exit(tls_check(&url));
    }
    println!("barehand {}", env!("CARGO_PKG_VERSION"));
}
