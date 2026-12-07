// Kani proofs of the trust decisions the release key and the signed pack index go through, with the crypto stubbed as a free answer (cargo kani -p goethe-core).

use crate::packs::{accepted_serial, answered};
use crate::release_key::{first_match, refusal};

fn refused(_: &str, _: &str) -> String {
    // The refusal text without formatting; the decision proven does not depend on it.
    String::new()
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(refusal, refused)]
fn a_signature_is_accepted_only_when_a_trusted_key_signed_it() {
    // Up to three compiled keys; a key's check answers yes only for the signer of a genuine signature, and any check may fail (temp folder, openssl).
    let keys: [u8; 3] = kani::any();
    let n: usize = kani::any_where(|n| *n <= 3);
    let (signer, genuine): (u8, bool) = (kani::any(), kani::any());
    let mut said_yes = false;
    let verdict = first_match("the list", &keys[..n], |k| {
        if kani::any() {
            return Err("openssl did not run".to_string());
        }
        let yes = genuine && *k == signer;
        said_yes |= yes;
        Ok(yes)
    });
    if verdict.is_ok() {
        assert!(genuine, "an unsigned or tampered list is accepted");
        assert!(keys[..n].contains(&signer), "a list signed by an untrusted key is accepted");
        assert!(said_yes, "a list no check passed is accepted");
    }
    if n == 0 {
        assert!(verdict.is_err(), "no compiled key accepts");
    }
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(refusal, refused)]
fn a_genuine_signature_by_any_trusted_key_is_accepted() {
    // The other direction, so the proof above is not vacuous: every compiled key, the second one of a rollover too, verifies its own signature.
    let keys: [u8; 3] = kani::any();
    let n: usize = kani::any_where(|n| *n >= 1 && *n <= 3);
    let signer: u8 = kani::any();
    kani::assume(keys[..n].contains(&signer));
    assert!(first_match("the list", &keys[..n], |k| Ok(*k == signer)).is_ok());
}

#[kani::proof]
fn a_pack_index_is_accepted_only_verified_with_a_serial_not_below_the_last() {
    // The serial plan and the pack update take: only from an engine exit 0 with a serial, never below the one installed.
    let (code, serial, last): (i32, Option<u64>, u64) = (kani::any(), kani::any(), kani::any());
    match accepted_serial(code, serial, last) {
        Ok(s) => assert!(code == 0 && serial == Some(s) && s >= last, "an unverified or rolled-back index is accepted"),
        Err(_) => assert!(code != 0 || serial.is_none_or(|s| s < last), "a verified current index is refused"),
    }
}

#[kani::proof]
#[kani::unwind(8)]
fn a_verify_the_engine_failed_is_never_an_answer() {
    // goethe-engine index verify and pack verify count as passed only on exit 0; exit 3, a "no" elsewhere, is a failure here.
    let code: i32 = kani::any();
    for what in ["index", "pack"] {
        assert_eq!(answered(&[what.to_string(), "verify".to_string()], code), code == 0);
    }
}
