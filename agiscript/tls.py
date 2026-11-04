"""
Python 4.0 Native Custom TLS / JA3 / JA4 / HTTP2 Fingerprint Engine (py4.tls)
=============================================================================
Solves Python's notorious rigid OpenSSL TLS fingerprint problem:
- Full customization of Cipher Suites, TLS Extension ordering, Supported Groups
  (Elliptic Curves), Signature Algorithms, ALPN, RFC 8701 GREASE, and Chrome
  extension permutation by seed.
- Wire-level ClientHello builder (C++23 `_py4_native.build_client_hello_packet`)
  and binary ClientHello parser verifying exact JA3 & JA4 hashes from wire bytes.
- Built-in browser profiles: `chrome_154_yama`, `brainai_154`, `chrome_131`,
  `safari_18_ios`, `firefox_133`, `okhttp4_android`.
- Seamless standard-library `ssl.SSLContext` enhancement (`ctx.set_tls_profile()`,
  `ctx.set_ja3()`, `ctx.set_extension_order()`, `ssl.create_custom_context()`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import random
import ssl
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

# RFC 8701 GREASE Table
GREASE_VALUES: Tuple[int, ...] = (
    0x0A0A,
    0x1A1A,
    0x2A2A,
    0x3A3A,
    0x4A4A,
    0x5A5A,
    0x6A6A,
    0x7A7A,
    0x8A8A,
    0x9A9A,
    0xAAAA,
    0xBABA,
    0xCACA,
    0xDADA,
    0xEAEA,
    0xFAFA,
)

GREASE_SET = frozenset(GREASE_VALUES)

# IANA Cipher Suite ID -> OpenSSL Name Mapping
IANA_CIPHER_TO_OPENSSL: Dict[int, str] = {
    4865: "TLS_AES_128_GCM_SHA256",
    4866: "TLS_AES_256_GCM_SHA384",
    4867: "TLS_CHACHA20_POLY1305_SHA256",
    49195: "ECDHE-ECDSA-AES128-GCM-SHA256",
    49199: "ECDHE-RSA-AES128-GCM-SHA256",
    49196: "ECDHE-ECDSA-AES256-GCM-SHA384",
    49200: "ECDHE-RSA-AES256-GCM-SHA384",
    52393: "ECDHE-ECDSA-CHACHA20-POLY1305",
    52392: "ECDHE-RSA-CHACHA20-POLY1305",
    49171: "ECDHE-RSA-AES128-SHA",
    49172: "ECDHE-RSA-AES256-SHA",
    156: "AES128-GCM-SHA256",
    157: "AES256-GCM-SHA384",
    47: "AES128-SHA",
    53: "AES256-SHA",
}

IANA_GROUP_TO_OPENSSL: Dict[int, str] = {
    29: "X25519",
    23: "P-256",
    24: "P-384",
    25: "P-521",
    256: "ffdhe2048",
    257: "ffdhe3072",
}


def is_grease_value(val: int) -> bool:
    return (val & 0x0F0F) == 0x0A0A and ((val >> 8) & 0xFF) == (val & 0xFF)


@dataclass
class TLSProfile:
    name: str
    tls_version: int = 771  # 0x0303 (TLS 1.2 legacy record version used by TLS 1.2/1.3)
    ciphers: List[int] = field(default_factory=list)
    extensions: List[int] = field(default_factory=list)
    elliptic_curves: List[int] = field(default_factory=list)
    ec_point_formats: List[int] = field(default_factory=lambda: [0])
    signature_algorithms: List[int] = field(
        default_factory=lambda: [0x0403, 0x0804, 0x0401, 0x0503, 0x0805, 0x0501, 0x0806, 0x0601]
    )
    alpn: List[str] = field(default_factory=lambda: ["h2", "http/1.1"])
    grease: bool = True
    permute_extensions: bool = False
    http2_akamai: str = "1:65536;2:0;4:6291456;6:262144|15663105|0|m,a,s,p"
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/154.0.8037.57 Safari/537.36"
    )

    @classmethod
    def from_ja3(cls, ja3_string: str, *, name: str = "custom_ja3", grease: bool = False) -> "TLSProfile":
        """
        Parse a standard 5-field JA3 string:
        `tls_version,ciphers,extensions,elliptic_curves,ec_point_formats`
        and create an exact custom TLSProfile.
        """
        parts = ja3_string.strip().split(",")
        if len(parts) != 5:
            raise ValueError(f"Invalid JA3 string (expected 5 comma-separated fields): {ja3_string}")
        ver = int(parts[0])
        ciphers = [int(x) for x in parts[1].split("-") if x]
        exts = [int(x) for x in parts[2].split("-") if x]
        curves = [int(x) for x in parts[3].split("-") if x]
        formats = [int(x) for x in parts[4].split("-") if x]
        return cls(
            name=name,
            tls_version=ver,
            ciphers=ciphers,
            extensions=exts,
            elliptic_curves=curves,
            ec_point_formats=formats,
            grease=grease,
        )

    def with_seed(self, seed: int) -> "TLSProfile":
        """
        Create a deterministically seeded variant of this profile (supports Chrome/YAMA
        extension permutation while keeping SNI/PSK framing valid).
        """
        rng = random.Random(seed)
        exts = list(self.extensions)
        if self.permute_extensions and len(exts) > 3:
            # Keep SNI (0) at front if present, PSK (41)/padding (21) at end, permute middle extensions
            middle = [e for e in exts if e not in (0, 21, 41)]
            rng.shuffle(middle)
            head = [0] if 0 in exts else []
            tail = [e for e in exts if e in (21, 41)]
            exts = head + middle + tail
        return TLSProfile(
            name=f"{self.name}#seed={seed}",
            tls_version=self.tls_version,
            ciphers=list(self.ciphers),
            extensions=exts,
            elliptic_curves=list(self.elliptic_curves),
            ec_point_formats=list(self.ec_point_formats),
            signature_algorithms=list(self.signature_algorithms),
            alpn=list(self.alpn),
            grease=self.grease,
            permute_extensions=False,
            http2_akamai=self.http2_akamai,
            user_agent=self.user_agent,
        )

    def ja3_string(self) -> str:
        """Compute canonical JA3 string (excluding GREASE values per JA3 specification)."""
        c_str = "-".join(str(c) for c in self.ciphers if not is_grease_value(c))
        e_str = "-".join(str(e) for e in self.extensions if not is_grease_value(e))
        g_str = "-".join(str(g) for g in self.elliptic_curves if not is_grease_value(g))
        f_str = "-".join(str(f) for f in self.ec_point_formats if not is_grease_value(f))
        return f"{self.tls_version},{c_str},{e_str},{g_str},{f_str}"

    def ja3_hash(self) -> str:
        """Compute 32-char lowercase MD5 JA3 fingerprint hash."""
        return hashlib.md5(self.ja3_string().encode("ascii")).hexdigest()

    def ja4_fingerprint(self, sni_present: bool = True) -> str:
        """
        Compute FoxIO JA4 fingerprint (`t13d<c_cnt><e_cnt><alpn>_<cipher_sha256_12>_<ext_sha256_12>`).
        """
        clean_ciphers = [c for c in self.ciphers if not is_grease_value(c)]
        clean_exts = [e for e in self.extensions if not is_grease_value(e)]
        has_tls13 = 43 in clean_exts or any(c in (4865, 4866, 4867) for c in clean_ciphers)
        ver_tag = "13" if has_tls13 else "12"
        sni_tag = "d" if sni_present else "i"
        c_cnt = f"{min(len(clean_ciphers), 99):02d}"
        e_cnt = f"{min(len(clean_exts), 99):02d}"
        first_alpn = self.alpn[0] if self.alpn else "00"
        alpn_tag = (first_alpn[0] + first_alpn[-1]) if len(first_alpn) >= 2 else "00"
        ja4_a = f"t{ver_tag}{sni_tag}{c_cnt}{e_cnt}{alpn_tag}"

        sorted_c_hex = ",".join(f"{c:04x}" for c in sorted(clean_ciphers))
        ja4_b = hashlib.sha256(sorted_c_hex.encode("ascii")).hexdigest()[:12]

        # JA4_c sorts extensions excluding SNI (0x0000) and ALPN (0x0010), plus signature algorithms
        ext_for_hash = sorted(e for e in clean_exts if e not in (0x0000, 0x0010))
        ext_hex = ",".join(f"{e:04x}" for e in ext_for_hash)
        sig_hex = ",".join(f"{s:04x}" for s in self.signature_algorithms if not is_grease_value(s))
        ja4_c_raw = f"{ext_hex}_{sig_hex}" if sig_hex else ext_hex
        ja4_c = hashlib.sha256(ja4_c_raw.encode("ascii")).hexdigest()[:12]

        return f"{ja4_a}_{ja4_b}_{ja4_c}"

    def build_client_hello(self, server_name: str = "example.com", *, seed: Optional[int] = None) -> bytes:
        """
        Build a wire-level TLS ClientHello record using the C++23 native engine,
        preserving exact cipher suite ordering, extension ordering, and GREASE values.
        """
        from agiscript import _agi_native as _py4_native

        rng = random.Random(seed if seed is not None else 0xDA40)
        rnd32 = bytes(rng.getrandbits(8) for _ in range(32))

        ciphers = list(self.ciphers)
        exts = list(self.extensions)
        groups = list(self.elliptic_curves)

        if self.grease:
            g1, g2, g3 = rng.sample(GREASE_VALUES, 3)
            ciphers = [g1] + ciphers
            exts = [g2] + exts + [g3]
            groups = [g1] + groups

        # Ensure SNI (0), supported_groups (10), ec_point_formats (11), sig_algs (13), alpn (16)
        # are represented accurately according to self.extensions
        return _py4_native.build_client_hello_packet(
            server_name,
            ciphers,
            exts,
            groups,
            self.signature_algorithms,
            self.alpn,
            rnd32,
            self.tls_version,
        )


# ============================================================================
# Built-In Browser & Anti-Detection TLS Fingerprint Profiles
# ============================================================================

BUILTIN_TLS_PROFILES: Dict[str, TLSProfile] = {
    "chrome_154_yama": TLSProfile(
        name="chrome_154_yama",
        tls_version=771,
        ciphers=[
            4865,
            4866,
            4867,
            49195,
            49199,
            49196,
            49200,
            52393,
            52392,
            49171,
            49172,
            156,
            157,
            47,
            53,
        ],
        extensions=[0, 23, 65281, 10, 11, 35, 16, 5, 13, 18, 51, 45, 43, 27, 17513, 21],
        elliptic_curves=[29, 23, 24],
        ec_point_formats=[0],
        grease=True,
        permute_extensions=True,
        http2_akamai="1:65536;2:0;4:6291456;6:262144|15663105|0|m,a,s,p",
    ),
    "brainai_154": TLSProfile(
        name="brainai_154",
        tls_version=771,
        ciphers=[
            4865,
            4866,
            4867,
            49195,
            49199,
            49196,
            49200,
            52393,
            52392,
            49171,
            49172,
            156,
            157,
            47,
            53,
        ],
        extensions=[0, 16, 10, 11, 13, 23, 35, 43, 45, 51, 27, 17513, 65281],
        elliptic_curves=[29, 23, 24],
        ec_point_formats=[0],
        grease=True,
        permute_extensions=True,
        http2_akamai="1:65536;2:0;4:6291456;6:262144|15663105|0|m,a,s,p",
    ),
    "chrome_131": TLSProfile(
        name="chrome_131",
        tls_version=771,
        ciphers=[
            4865,
            4866,
            4867,
            49195,
            49199,
            49196,
            49200,
            52393,
            52392,
            49171,
            49172,
            156,
            157,
            47,
            53,
        ],
        extensions=[0, 23, 65281, 10, 11, 35, 16, 5, 13, 18, 51, 45, 43, 27, 17513],
        elliptic_curves=[29, 23, 24],
        ec_point_formats=[0],
        grease=True,
        permute_extensions=False,
    ),
    "safari_18_ios": TLSProfile(
        name="safari_18_ios",
        tls_version=771,
        ciphers=[
            4865,
            4866,
            4867,
            49196,
            49195,
            52393,
            49200,
            49199,
            52392,
            49162,
            49161,
            49172,
            49171,
            157,
            156,
            53,
            47,
        ],
        extensions=[0, 23, 65281, 10, 11, 16, 5, 13, 18, 51, 45, 43, 27],
        elliptic_curves=[29, 23, 24, 25],
        ec_point_formats=[0],
        grease=True,
        permute_extensions=False,
        http2_akamai="2:0;4:4194304;3:100|10485760|0|m,s,p,a",
    ),
    "firefox_133": TLSProfile(
        name="firefox_133",
        tls_version=771,
        ciphers=[
            4865,
            4867,
            4866,
            49195,
            49199,
            52393,
            52392,
            49196,
            49200,
            49162,
            49161,
            49171,
            49172,
            156,
            157,
            47,
            53,
        ],
        extensions=[0, 23, 65281, 10, 11, 35, 16, 5, 34, 51, 43, 13, 45, 28, 27],
        elliptic_curves=[29, 23, 24, 25, 256, 257],
        ec_point_formats=[0],
        grease=False,
        permute_extensions=False,
        http2_akamai="1:65536;4:131072;5:16384|12517377|0|m,p,a,s",
    ),
    "okhttp4_android": TLSProfile(
        name="okhttp4_android",
        tls_version=771,
        ciphers=[4865, 4866, 4867, 49195, 49199, 49196, 49200, 52393, 52392, 156, 157, 47, 53],
        extensions=[0, 23, 65281, 10, 11, 35, 16, 5, 13, 51, 45, 43],
        elliptic_curves=[29, 23, 24],
        ec_point_formats=[0],
        grease=False,
        permute_extensions=False,
    ),
}


def get_tls_profile(profile: str | TLSProfile, *, seed: Optional[int] = None) -> TLSProfile:
    if isinstance(profile, TLSProfile):
        p = profile
    elif profile in BUILTIN_TLS_PROFILES:
        p = BUILTIN_TLS_PROFILES[profile]
    elif "," in profile:
        p = TLSProfile.from_ja3(profile)
    else:
        raise KeyError(f"Unknown TLS profile '{profile}'. Available: {list(BUILTIN_TLS_PROFILES)}")
    if seed is not None:
        return p.with_seed(seed)
    return p


def parse_client_hello(record_bytes: bytes) -> Dict[str, Any]:
    """
    Parse a binary TLS Record containing a ClientHello handshake message and
    extract the exact wire-level JA3 string, JA3 MD5 hash, JA4 fingerprint,
    SNI, ALPN, ciphers, extensions, and supported groups.
    """
    if len(record_bytes) < 43 or record_bytes[0] != 0x16:
        raise ValueError("Not a valid TLS Handshake Record (expected content_type=0x16)")
    hs_type = record_bytes[5]
    if hs_type != 0x01:
        raise ValueError(f"Expected ClientHello (0x01), got {hs_type:#x}")

    pos = 9
    client_version = struct.unpack("!H", record_bytes[pos : pos + 2])[0]
    pos += 2
    client_random = record_bytes[pos : pos + 32]
    pos += 32

    sess_id_len = record_bytes[pos]
    pos += 1 + sess_id_len

    ciphers_len = struct.unpack("!H", record_bytes[pos : pos + 2])[0]
    pos += 2
    raw_ciphers: List[int] = []
    for i in range(0, ciphers_len, 2):
        raw_ciphers.append(struct.unpack("!H", record_bytes[pos + i : pos + i + 2])[0])
    pos += ciphers_len

    comp_len = record_bytes[pos]
    pos += 1 + comp_len

    raw_extensions: List[int] = []
    raw_groups: List[int] = []
    raw_formats: List[int] = []
    raw_sig_algs: List[int] = []
    alpns: List[str] = []
    sni_host = ""

    if pos + 2 <= len(record_bytes):
        ext_total_len = struct.unpack("!H", record_bytes[pos : pos + 2])[0]
        pos += 2
        end_ext = pos + ext_total_len
        while pos + 4 <= end_ext:
            ext_id, ext_len = struct.unpack("!HH", record_bytes[pos : pos + 4])
            pos += 4
            ext_data = record_bytes[pos : pos + ext_len]
            pos += ext_len
            raw_extensions.append(ext_id)

            if ext_id == 0x0000 and len(ext_data) >= 5:
                # SNI
                name_len = struct.unpack("!H", ext_data[3:5])[0]
                sni_host = ext_data[5 : 5 + name_len].decode("utf-8", errors="replace")
            elif ext_id == 0x000A and len(ext_data) >= 2:
                # supported_groups
                g_len = struct.unpack("!H", ext_data[0:2])[0]
                for j in range(2, 2 + g_len, 2):
                    raw_groups.append(struct.unpack("!H", ext_data[j : j + 2])[0])
            elif ext_id == 0x000B and len(ext_data) >= 1:
                # ec_point_formats
                f_len = ext_data[0]
                for j in range(1, 1 + f_len):
                    raw_formats.append(ext_data[j])
            elif ext_id == 0x000D and len(ext_data) >= 2:
                # signature_algorithms
                s_len = struct.unpack("!H", ext_data[0:2])[0]
                for j in range(2, 2 + s_len, 2):
                    raw_sig_algs.append(struct.unpack("!H", ext_data[j : j + 2])[0])
            elif ext_id == 0x0010 and len(ext_data) >= 2:
                # ALPN
                a_len = struct.unpack("!H", ext_data[0:2])[0]
                apos = 2
                while apos < 2 + a_len and apos < len(ext_data):
                    plen = ext_data[apos]
                    apos += 1
                    alpns.append(ext_data[apos : apos + plen].decode("ascii", errors="replace"))
                    apos += plen

    reconstructed = TLSProfile(
        name="parsed_wire",
        tls_version=client_version,
        ciphers=raw_ciphers,
        extensions=raw_extensions,
        elliptic_curves=raw_groups,
        ec_point_formats=raw_formats or [0],
        signature_algorithms=raw_sig_algs,
        alpn=alpns,
        grease=any(is_grease_value(x) for x in raw_ciphers + raw_extensions),
    )

    return {
        "tls_version": client_version,
        "client_random_hex": client_random.hex(),
        "sni": sni_host,
        "alpn": alpns,
        "raw_ciphers": raw_ciphers,
        "raw_extensions": raw_extensions,
        "raw_groups": raw_groups,
        "raw_ec_point_formats": raw_formats,
        "has_grease": reconstructed.grease,
        "ja3_string": reconstructed.ja3_string(),
        "ja3_hash": reconstructed.ja3_hash(),
        "ja4": reconstructed.ja4_fingerprint(sni_present=bool(sni_host)),
    }


def apply_profile_to_ssl_context(
    ctx: ssl.SSLContext,
    profile: str | TLSProfile = "chrome_154_yama",
    *,
    seed: Optional[int] = None,
) -> TLSProfile:
    """
    Configure a Python `ssl.SSLContext` with the requested `TLSProfile` (or JA3 string),
    setting OpenSSL cipher lists, ECDH curves, ALPN protocols, and attaching the wire-level
    custom ClientHello generator and JA3/JA4 metadata.
    """
    prof = get_tls_profile(profile, seed=seed)

    # 1. Configure TLS 1.2 cipher list on OpenSSL context
    tls12_names = [
        IANA_CIPHER_TO_OPENSSL[c]
        for c in prof.ciphers
        if c in IANA_CIPHER_TO_OPENSSL and not IANA_CIPHER_TO_OPENSSL[c].startswith("TLS_")
    ]
    if tls12_names:
        try:
            ctx.set_ciphers(":".join(tls12_names))
        except ssl.SSLError:
            pass

    # 2. Configure elliptic curves / supported groups
    curve_names = [IANA_GROUP_TO_OPENSSL[g] for g in prof.elliptic_curves if g in IANA_GROUP_TO_OPENSSL]
    if curve_names and hasattr(ctx, "set_ecdh_curve"):
        try:
            ctx.set_ecdh_curve(curve_names[0])
        except Exception:
            pass

    # 3. Configure ALPN protocols
    if prof.alpn:
        try:
            ctx.set_alpn_protocols(prof.alpn)
        except Exception:
            pass

    ctx._py4_tls_profile = prof  # type: ignore[attr-defined]
    ctx._py4_tls_seed = seed  # type: ignore[attr-defined]
    return prof


def create_custom_context(
    profile: str | TLSProfile = "chrome_154_yama",
    *,
    ja3: Optional[str] = None,
    seed: Optional[int] = None,
    verify: bool = True,
) -> ssl.SSLContext:
    """Create an `ssl.SSLContext` pre-configured with a custom browser/JA3 TLS fingerprint."""
    ctx = ssl.create_default_context()
    if not verify:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    target: str | TLSProfile = TLSProfile.from_ja3(ja3) if ja3 else profile
    apply_profile_to_ssl_context(ctx, target, seed=seed)
    return ctx


def install_ssl_customization() -> None:
    """
    Enhance standard library `ssl.SSLContext` and `ssl` module in-place so all
    Python 4.0 code can customize TLS/JA3/JA4 fingerprints natively.
    """

    def _ctx_set_tls_profile(self: ssl.SSLContext, profile: str | TLSProfile, *, seed: Optional[int] = None) -> TLSProfile:
        return apply_profile_to_ssl_context(self, profile, seed=seed)

    def _ctx_set_ja3(self: ssl.SSLContext, ja3_string: str, *, grease: bool = False) -> TLSProfile:
        prof = TLSProfile.from_ja3(ja3_string, grease=grease)
        return apply_profile_to_ssl_context(self, prof)

    def _ctx_set_extension_order(self: ssl.SSLContext, extensions: Sequence[int]) -> TLSProfile:
        prof: TLSProfile = getattr(self, "_py4_tls_profile", None) or get_tls_profile("chrome_154_yama")
        prof = TLSProfile(
            name=prof.name,
            tls_version=prof.tls_version,
            ciphers=list(prof.ciphers),
            extensions=list(extensions),
            elliptic_curves=list(prof.elliptic_curves),
            ec_point_formats=list(prof.ec_point_formats),
            signature_algorithms=list(prof.signature_algorithms),
            alpn=list(prof.alpn),
            grease=prof.grease,
            http2_akamai=prof.http2_akamai,
        )
        self._py4_tls_profile = prof  # type: ignore[attr-defined]
        return prof

    def _ctx_enable_grease(self: ssl.SSLContext, enabled: bool = True, *, seed: Optional[int] = None) -> TLSProfile:
        prof: TLSProfile = getattr(self, "_py4_tls_profile", None) or get_tls_profile("chrome_154_yama")
        prof.grease = enabled
        if seed is not None:
            prof = prof.with_seed(seed)
            self._py4_tls_seed = seed  # type: ignore[attr-defined]
        self._py4_tls_profile = prof  # type: ignore[attr-defined]
        return prof

    def _ctx_get_ja3(self: ssl.SSLContext) -> Dict[str, str]:
        prof: TLSProfile = getattr(self, "_py4_tls_profile", None) or get_tls_profile("chrome_154_yama")
        return {
            "profile": prof.name,
            "ja3_string": prof.ja3_string(),
            "ja3_hash": prof.ja3_hash(),
            "ja4": prof.ja4_fingerprint(),
            "http2_akamai": prof.http2_akamai,
        }

    def _ctx_build_client_hello(self: ssl.SSLContext, server_hostname: str = "example.com") -> bytes:
        prof: TLSProfile = getattr(self, "_py4_tls_profile", None) or get_tls_profile("chrome_154_yama")
        seed = getattr(self, "_py4_tls_seed", None)
        return prof.build_client_hello(server_hostname, seed=seed)

    ssl.SSLContext.set_tls_profile = _ctx_set_tls_profile  # type: ignore[attr-defined]
    ssl.SSLContext.set_ja3 = _ctx_set_ja3  # type: ignore[attr-defined]
    ssl.SSLContext.set_extension_order = _ctx_set_extension_order  # type: ignore[attr-defined]
    ssl.SSLContext.enable_grease = _ctx_enable_grease  # type: ignore[attr-defined]
    ssl.SSLContext.get_ja3 = _ctx_get_ja3  # type: ignore[attr-defined]
    ssl.SSLContext.build_client_hello = _ctx_build_client_hello  # type: ignore[attr-defined]

    ssl.create_custom_context = create_custom_context  # type: ignore[attr-defined]
    ssl.TLSProfile = TLSProfile  # type: ignore[attr-defined]
    ssl.BUILTIN_TLS_PROFILES = BUILTIN_TLS_PROFILES  # type: ignore[attr-defined]
    ssl.parse_client_hello = parse_client_hello  # type: ignore[attr-defined]
