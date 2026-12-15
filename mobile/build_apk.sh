#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# mobile/build_apk.sh
# ---------------------------------------------------------------------------
# Builds app-debug.apk WITHOUT root, using a portable toolchain:
#   - Temurin JDK 17          (downloaded into .toolchain/)
#   - Android command-line tools + SDK (platform 34, build-tools 34)
#   - Gradle 8.7
#
# Everything lands in  <project>/.toolchain  and can be deleted afterwards.
# Run:  bash mobile/build_apk.sh
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TC="$ROOT/.toolchain"
mkdir -p "$TC"

echo ">> [1/6] JDK 17"
if [[ ! -x "$TC/jdk/bin/java" ]]; then
  curl -fsSL -o "$TC/jdk.tar.gz" \
    "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse?project=jdk"
  mkdir -p "$TC/jdk"
  tar -xzf "$TC/jdk.tar.gz" -C "$TC/jdk" --strip-components=1
fi
export JAVA_HOME="$TC/jdk"
export PATH="$JAVA_HOME/bin:$PATH"
java -version 2>&1 | head -1

echo ">> [2/6] Android command-line tools"
if [[ ! -x "$TC/android-sdk/cmdline-tools/latest/bin/sdkmanager" ]]; then
  curl -fsSL -o "$TC/cmdline-tools.zip" \
    "https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip"
  mkdir -p "$TC/android-sdk/cmdline-tools"
  unzip -q -o "$TC/cmdline-tools.zip" -d "$TC/android-sdk/cmdline-tools"
  mv "$TC/android-sdk/cmdline-tools/cmdline-tools" "$TC/android-sdk/cmdline-tools/latest"
fi
export ANDROID_HOME="$TC/android-sdk"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
export PATH="$ANDROID_HOME/cmdline-tools/latest/bin:$PATH"

echo ">> [3/6] accept licenses"
yes | sdkmanager --licenses >/dev/null 2>&1 || true

echo ">> [4/6] install SDK packages (platform 34, build-tools 34)"
sdkmanager "platform-tools" "platforms;android-34" "build-tools;34.0.0" >/dev/null

echo ">> [5/6] Gradle 8.7"
if [[ ! -x "$TC/gradle/bin/gradle" ]]; then
  curl -fsSL -o "$TC/gradle.zip" "https://services.gradle.org/distributions/gradle-8.7-bin.zip"
  unzip -q -o "$TC/gradle.zip" -d "$TC"
  ln -sfn "$TC/gradle-8.7" "$TC/gradle"
fi
export PATH="$TC/gradle/bin:$PATH"
gradle --version | grep -E "Gradle|JVM" | head -2

echo ">> [6/6] assembling APK"
cd "$ROOT/mobile"
echo "sdk.dir=$ANDROID_HOME" > local.properties
gradle --no-daemon --console=plain assembleDebug

APK="$ROOT/mobile/app/build/outputs/apk/debug/app-debug.apk"
echo
if [[ -f "$APK" ]]; then
  cp "$APK" "$ROOT/LeafDoctor.apk"
  echo ">> SUCCESS: $APK"
  echo ">> copied to: $ROOT/LeafDoctor.apk"
  ls -lh "$ROOT/LeafDoctor.apk"
else
  echo ">> BUILD FAILED: apk not found"; exit 1
fi