; VisiMove Windows installer. Build after PyInstaller:
;   ISCC.exe packaging\visimove.iss   ->  build\installer\VisiMove-Setup-<version>.exe
; Per-user install (no admin prompt); user data lives in %LOCALAPPDATA%\VisiMove and is kept on uninstall.

#define AppVersion "1.0.0"

[Setup]
AppId={{6C1E5A52-8F0B-4E7B-9C1D-2B7A4D3E9F10}
AppName=VisiMove
AppVersion={#AppVersion}
AppPublisher=VisiMove
DefaultDirName={localappdata}\Programs\VisiMove
DefaultGroupName=VisiMove
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\build\installer
OutputBaseFilename=VisiMove-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\VisiMove.exe

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\build\dist\VisiMove\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\VisiMove"; Filename: "{app}\VisiMove.exe"
Name: "{group}\Uninstall VisiMove"; Filename: "{uninstallexe}"
Name: "{userdesktop}\VisiMove"; Filename: "{app}\VisiMove.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VisiMove.exe"; Description: "Start VisiMove"; Flags: nowait postinstall skipifsilent
