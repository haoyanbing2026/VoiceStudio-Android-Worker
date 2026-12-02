# P3 Manager Android Qualification Patch

**Status: prepared, not applied to production.**

The Android Worker cannot be enabled against the production Manager until the Manager explicitly recognizes the Android backend and validates its sampling receipt. The Android client currently blocks all non-loopback P3 traffic.

## What the patch changes

The guarded patcher modifies only `p3_execution_control.py`:

1. Adds backend `qwen3_tts_cpp`, platform `android-arm64`, and sampling contract `voicestudio-qwen3-android-native-v1`.
2. Requires a supported Qwen3-TTS model ID prefix, a 64-character model fingerprint, and a non-empty worker version for Android qualification.
3. Adds the optional `require_android` task route and prevents Android from claiming tasks without a validated D1/D4/CUSTOM sampling profile.
4. Validates Android's six requested/applied sampling parameters, empty unsupported map, sampling contract, subtalker policy and coordinator-assigned attempt seed.
5. Creates new Android nodes disabled by default. An operator must explicitly enable the node after review.

The patch does not modify Manager service configuration, update channels, Mac/Surface/Huawei identities, production database contents, or service processes.

## Pinned source requirement

The patcher accepts only this exact handoff source SHA256:

`53a034eb18e74b10127656b3afeed88cff4885c2633cc8a2ce93d502eac9506e`

Expected patched SHA256:

`e3817133501fc9408d64596e6e93b9e42981de003c7ddd6692d3a43865e2a7d6`

If the live Manager source differs, the script refuses to change it. Reconcile the source version first; do not bypass the check.

## Dry run on the Windows Manager

Run from a checkout containing `tools/apply_p3_android_manager_qualification.py`:

```powershell
py -3.11 .\tools\apply_p3_android_manager_qualification.py --target D:\VoiceStudio-GPU\Network\p3_execution_control.py
```

The default is dry-run only. It verifies the original SHA, applies the patch in memory, checks Python syntax, and prints the expected output SHA. No file is written.

## Apply only after review

```powershell
py -3.11 .\tools\apply_p3_android_manager_qualification.py --target D:\VoiceStudio-GPU\Network\p3_execution_control.py --apply
```

The script creates a timestamped backup and atomically replaces only the target source file. It does **not** restart the Manager service.

After application, run the isolated P3 verifier and Android qualification tests first. Keep the Android node disabled. Do not restart or enable production Android scheduling until those tests pass and the operator explicitly approves it.

## Android-side release gate

The Android source currently contains:

`MANAGER_SIDE_ANDROID_QUALIFICATION_DEPLOYED = false`

Do not change this constant to true until:
- the Manager patch has been applied to the intended source version;
- the isolated Manager qualification tests pass;
- the Android P3 Lab registration/heartbeat/control test passes;
- the node is registered with the real model fingerprint and correct sampling contract.

The first production pilot should still begin with the Android node disabled, then be manually enabled for one short task.
