; Inno Setup script cho monas — cai per-user vao %LOCALAPPDATA%\Programs\monas, khong can elevation.
; Do ISCC.exe: iscc packaging\monas.iss (build.bat tu chay buoc nay neu co ISCC).

#define AppName "monas"
#define AppVersion "0.1.0"

[Setup]
AppId={{2B7E9C41-6D8A-4F3E-9B52-7A1D0C6E4F18}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=monas
SetupIconFile=..\assets\monas.ico
DefaultDirName={localappdata}\Programs\monas
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\release
OutputBaseFilename=monas-{#AppVersion}-win-x64-setup
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
UninstallDisplayName=monas {#AppVersion}

[Files]
Source: "..\release\monas-{#AppVersion}-win-x64\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\monas"; Filename: "{app}\mn.exe"; Parameters: "serve --tray"; WorkingDir: "{app}"

[Tasks]
Name: "startup"; Description: "Chạy monas cùng Windows (khởi động khi đăng nhập)"; GroupDescription: "Khác:"; Flags: checkedonce

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "monas"; ValueData: """{app}\mn.exe"" serve --tray"; Tasks: startup; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Check: NeedsAddPath

[Code]
// Chen {app} vao PATH user mot lan duy nhat (chuoi co san = khong lam gi).
function NeedsAddPath(): Boolean;
var
  OldPath: String;
begin
  OldPath := '';
  if not RegQueryStringValue(HKCU, 'Environment', 'Path', OldPath) then
    OldPath := '';
  OldPath := ';' + Uppercase(OldPath) + ';';
  Result := Pos(';' + Uppercase(ExpandConstant('{app}')) + ';', OldPath) = 0;
end;
