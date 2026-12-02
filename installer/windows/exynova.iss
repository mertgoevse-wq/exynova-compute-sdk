; ExyNova Windows Installer Script (Inno Setup 6)
; License: Apache-2.0 (Zero-GPL)

#ifndef MyAppName
  #define MyAppName "ExyNova"
#endif
#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif
#ifndef MyAppPublisher
  #define MyAppPublisher "ExyNova Project"
#endif
#ifndef MyAppURL
  #define MyAppURL "https://github.com/exynova/exynova"
#endif
#ifndef MyAppExeName
  #define MyAppExeName "exynova_cli.exe"
#endif
#ifndef SourceRoot
  #define SourceRoot "..\.."
#endif
#ifndef BinDir
  #define BinDir SourceRoot + "\build-host\Release"
#endif

[Setup]
AppId={{7E6B4F91-3C4A-4D8E-9A2B-6F1C8D5E4A10}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
LicenseFile={#SourceRoot}\LICENSE
OutputDir={#SourceRoot}\local_artifacts\releases\windows
OutputBaseFilename=ExyNova-Setup-{#MyAppVersion}-win64
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Uninstallable=yes
UninstallDisplayIcon={app}\bin\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "addtopath"; Description: "Add ExyNova CLI (bin) to User PATH"; GroupDescription: "System integration:"; Flags: unchecked

[Files]
Source: "{#SourceRoot}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceRoot}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BinDir}\{#MyAppExeName}"; DestDir: "{app}\bin"; Flags: ignoreversion
Source: "{#SourceRoot}\windows\exynova_desktop.py"; DestDir: "{app}\windows"; Flags: ignoreversion
Source: "{#SourceRoot}\windows\controllers\*"; DestDir: "{app}\windows\controllers"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\windows\static\*"; DestDir: "{app}\windows\static"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\apps\cli\*"; DestDir: "{app}\apps\cli"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\apps\studio_web\*"; DestDir: "{app}\apps\studio_web"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\apps\node_bridge\*"; DestDir: "{app}\apps\node_bridge"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\compiler\*"; DestDir: "{app}\compiler"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\contracts\*"; DestDir: "{app}\contracts"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\extensions\*"; DestDir: "{app}\extensions"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\harness\*"; DestDir: "{app}\harness"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\integrations\*"; DestDir: "{app}\integrations"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\tools\music\*"; DestDir: "{app}\tools\music"; Excludes: "*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceRoot}\scripts\exynova.cmd"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#SourceRoot}\scripts\start_desktop_lab.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion

[Icons]
Name: "{group}\ExyNova Lab Desktop"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\scripts\start_desktop_lab.ps1"""; WorkingDir: "{app}"
Name: "{group}\ExyNova CLI"; Filename: "cmd.exe"; Parameters: "/K ""{app}\scripts\exynova.cmd"" doctor"; WorkingDir: "{app}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\ExyNova Lab Desktop"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\scripts\start_desktop_lab.ps1"""; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}\bin"; Tasks: addtopath; Check: NeedsAddPath(ExpandConstant('{app}\bin'))

[UninstallDelete]
Type: filesandordirs; Name: "{app}\local_artifacts"
Type: filesandordirs; Name: "{app}\__pycache__"

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + UpperCase(Param) + ';', ';' + UpperCase(OrigPath) + ';') = 0;
end;
