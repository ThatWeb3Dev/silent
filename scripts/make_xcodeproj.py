"""Regenerates SILENT.xcodeproj. Xcode 16 or later picks up files in App/Sources by itself."""
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
u = lambda s: hashlib.md5(s.encode()).hexdigest()[:24].upper()
RES = sorted(f for f in os.listdir(f"{ROOT}/App/Resources") if f.endswith((".otf", ".ttf", ".icns")))
files = [f'{u(f)} /* {f} */ = {{isa = PBXFileReference; path = "{f}"; sourceTree = "<group>"; }};'
         for f in RES + ["Info.plist", "SILENT.entitlements"]]
builds = [f'{u("b" + f)} /* {f} in Resources */ = {{isa = PBXBuildFile; fileRef = {u(f)}; }};' for f in RES]
settings = dict(
    ARCHS="arm64", CODE_SIGN_ENTITLEMENTS="App/Resources/SILENT.entitlements", CODE_SIGN_IDENTITY="-",
    CODE_SIGN_STYLE="Manual", ENABLE_APP_SANDBOX="NO", ENABLE_HARDENED_RUNTIME="NO",
    ENABLE_USER_SCRIPT_SANDBOXING="NO", GENERATE_INFOPLIST_FILE="NO", INFOPLIST_FILE="App/Resources/Info.plist",
    MACOSX_DEPLOYMENT_TARGET="14.0", PRODUCT_BUNDLE_IDENTIFIER="com.silent.app", PRODUCT_NAME="SILENT",
    SDKROOT="macosx", SWIFT_VERSION="5.0")
def config(name, extra):
    body = " ".join(f'{k} = "{v}";' for k, v in {**settings, **extra}.items())
    return f'{u("c" + name)} /* {name} */ = {{isa = XCBuildConfiguration; buildSettings = {{ {body} }}; name = {name}; }};'
def plain(name):
    return f'{u("p" + name)} /* {name} */ = {{isa = XCBuildConfiguration; buildSettings = {{ }}; name = {name}; }};'
script = ('rsync -a --delete --exclude tests --exclude __pycache__ --exclude .pytest_cache --exclude .venv '
          '\\"$SRCROOT/engine\\" \\"$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/\\"\\n')
nl = "\n\t\t"
text = f"""// !$*UTF8*$!
{{
	archiveVersion = 1;
	classes = {{ }};
	objectVersion = 77;
	objects = {{
		{nl.join(builds)}
		{nl.join(files)}
		{u("app")} /* SILENT.app */ = {{isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = SILENT.app; sourceTree = BUILT_PRODUCTS_DIR; }};
		{u("engine")} /* engine */ = {{isa = PBXFileReference; lastKnownFileType = folder; path = engine; sourceTree = "<group>"; }};
		{u("sources")} /* Sources */ = {{isa = PBXFileSystemSynchronizedRootGroup; name = Sources; path = App/Sources; sourceTree = "<group>"; }};
		{u("resources")} /* Resources */ = {{isa = PBXGroup; children = ( {" ".join(u(f) + "," for f in RES + ["Info.plist", "SILENT.entitlements"])} ); name = Resources; path = App/Resources; sourceTree = "<group>"; }};
		{u("products")} /* Products */ = {{isa = PBXGroup; children = ( {u("app")}, ); name = Products; sourceTree = "<group>"; }};
		{u("main")} = {{isa = PBXGroup; children = ( {u("sources")}, {u("resources")}, {u("engine")}, {u("products")}, ); sourceTree = "<group>"; }};
		{u("sp")} /* Sources */ = {{isa = PBXSourcesBuildPhase; buildActionMask = 2147483647; files = ( ); runOnlyForDeploymentPostprocessing = 0; }};
		{u("fp")} /* Frameworks */ = {{isa = PBXFrameworksBuildPhase; buildActionMask = 2147483647; files = ( ); runOnlyForDeploymentPostprocessing = 0; }};
		{u("rp")} /* Resources */ = {{isa = PBXResourcesBuildPhase; buildActionMask = 2147483647; files = ( {" ".join(u("b" + f) + "," for f in RES)} ); runOnlyForDeploymentPostprocessing = 0; }};
		{u("ep")} /* Copy engine */ = {{isa = PBXShellScriptBuildPhase; alwaysOutOfDate = 1; buildActionMask = 2147483647; files = ( ); inputPaths = ( ); outputPaths = ( ); name = "Copy engine"; runOnlyForDeploymentPostprocessing = 0; shellPath = /bin/sh; shellScript = "{script}"; }};
		{u("target")} /* SILENT */ = {{isa = PBXNativeTarget; buildConfigurationList = {u("cl")}; buildPhases = ( {u("sp")}, {u("fp")}, {u("rp")}, {u("ep")}, ); buildRules = ( ); dependencies = ( ); fileSystemSynchronizedGroups = ( {u("sources")}, ); name = SILENT; productName = SILENT; productReference = {u("app")}; productType = "com.apple.product-type.application"; }};
		{u("project")} /* Project object */ = {{isa = PBXProject; attributes = {{ LastUpgradeCheck = 1600; }}; buildConfigurationList = {u("pl")}; developmentRegion = en; hasScannedForEncodings = 0; knownRegions = ( en, Base, ); mainGroup = {u("main")}; productRefGroup = {u("products")}; projectDirPath = ""; projectRoot = ""; targets = ( {u("target")}, ); }};
		{config("Debug", dict(SWIFT_OPTIMIZATION_LEVEL="-Onone", ONLY_ACTIVE_ARCH="YES"))}
		{config("Release", dict(SWIFT_COMPILATION_MODE="wholemodule"))}
		{plain("Debug")}
		{plain("Release")}
		{u("cl")} = {{isa = XCConfigurationList; buildConfigurations = ( {u("cDebug")}, {u("cRelease")}, ); defaultConfigurationIsVisible = 0; defaultConfigurationName = Release; }};
		{u("pl")} = {{isa = XCConfigurationList; buildConfigurations = ( {u("pDebug")}, {u("pRelease")}, ); defaultConfigurationIsVisible = 0; defaultConfigurationName = Release; }};
	}};
	rootObject = {u("project")} /* Project object */;
}}
"""
os.makedirs(f"{ROOT}/SILENT.xcodeproj", exist_ok=True)
with open(f"{ROOT}/SILENT.xcodeproj/project.pbxproj", "w") as f:
    f.write(text)
