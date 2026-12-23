; setup.exe: the "Next, Next" installer of IAMule. It only asks; installing is install.ps1's
; job, so that there is one "Installed apps" entry, one uninstaller and the same updates as
; with the zip. Per user: an administrator is asked for only for the firewall rules.
;
; Built by build-setup.ps1 (Inno Setup 6.3 or later):
;   ISCC /DAppVersion=X.Y.Z /DArch=x64 /DPayload=<folder of the release files> /O<out> iamule.iss

#ifndef AppVersion
  #error AppVersion is not defined: build with build-setup.ps1
#endif
#ifndef Payload
  #error Payload is not defined: build with build-setup.ps1
#endif
#ifndef Arch
  #define Arch "x64"
#endif

[Setup]
AppId=IAMule-setup
AppName=IAMule
AppVersion={#AppVersion}
AppPublisher=IAMule
PrivilegesRequired=lowest
#if Arch == "arm64"
ArchitecturesAllowed=arm64
ArchitecturesInstallIn64BitMode=arm64
#else
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#endif
; install.ps1 writes the "Installed apps" entry and the uninstaller: setup adds none.
Uninstallable=no
DefaultDirName={code:DefaultDir}
DisableProgramGroupPage=yes
DisableDirPage=no
DisableReadyPage=no
DisableWelcomePage=no
DirExistsWarning=no
SetupIconFile=..\..\assets\icon\iamule.ico
WizardStyle=modern
Compression=lzma2
OutputBaseFilename=iamule-{#AppVersion}-windows-{#Arch}-setup

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[CustomMessages]
en.ModelsTitle=Models folder
es.ModelsTitle=Carpeta de los modelos
en.ModelsDescription=Where should the models be kept?
es.ModelsDescription=¿Dónde se guardan los modelos?
en.ModelsNote=Models take several GB each. Those you already have are not moved or copied.
es.ModelsNote=Cada modelo ocupa varios GB. Los que ya tienes no se mueven ni se copian.
en.FreeSpace=Free space: %1 GB
es.FreeSpace=Espacio libre: %1 GB
en.FirewallTask=Allow other nodes to connect (adds a Windows firewall rule; asks for an administrator)
es.FirewallTask=Permitir que otros nodos se conecten (crea una regla en el cortafuegos de Windows; pide administrador)
en.FirewallGroup=Network:
es.FirewallGroup=Red:
en.FirewallSummary=Firewall: allow other nodes to connect
es.FirewallSummary=Cortafuegos: permitir que otros nodos se conecten
en.ModelsInside=The models folder cannot be inside the program folder.
es.ModelsInside=La carpeta de los modelos no puede estar dentro de la del programa.
en.NotAFolder=That is a file, not a folder.
es.NotAFolder=Eso es un archivo, no una carpeta.
en.ProgramTaken=That folder already has files or folders with names IAMule uses (%1), which installing would replace. Choose another one.
es.ProgramTaken=Esa carpeta ya tiene archivos o carpetas con nombres que usa IAMule (%1) y la instalación los sustituiría. Elige otra.
en.FullPath=Write the full path of a folder, for example D:\Models.
es.FullPath=Escribe la ruta completa de una carpeta, por ejemplo D:\Modelos.
en.Installing=Installing IAMule…
es.Installing=Instalando IAMule…
en.Failed=IAMule could not be installed:
es.Failed=No se ha podido instalar IAMule:
en.FailedHeading=IAMule was not installed
es.FailedHeading=IAMule no se ha instalado
en.FailedLabel=Fix what the message said and run this installer again.
es.FailedLabel=Corrige lo que decía el mensaje y vuelve a ejecutar el instalador.

[Tasks]
Name: "firewall"; Description: "{cm:FirewallTask}"; GroupDescription: "{cm:FirewallGroup}"

[Files]
; Unpacked to a temporary folder, from which install.ps1 installs them.
Source: "{#Payload}\iamule.exe"; DestDir: "{tmp}\payload"
Source: "{#Payload}\iamule-app.exe"; DestDir: "{tmp}\payload"
Source: "{#Payload}\install.ps1"; DestDir: "{tmp}\payload"
Source: "{#Payload}\uninstall.ps1"; DestDir: "{tmp}\payload"
Source: "{#Payload}\firewall.ps1"; DestDir: "{tmp}\payload"
#if Arch == "x64"
; release.bat stops before this if one is missing; a local trial build may lack them.
Source: "{#Payload}\iamule-cuda12.exe"; DestDir: "{tmp}\payload"; Flags: skipifsourcedoesntexist
Source: "{#Payload}\cuda\*"; DestDir: "{tmp}\payload\cuda"; Flags: recursesubdirs skipifsourcedoesntexist
Source: "{#Payload}\ggml\*"; DestDir: "{tmp}\payload\ggml"; Flags: recursesubdirs skipifsourcedoesntexist
#endif

[Run]
Filename: "{app}\iamule-app.exe"; Description: "{cm:LaunchProgram,IAMule}"; Flags: nowait postinstall skipifsilent; Check: Succeeded

[Code]
const
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\IAMule';

var
  ModelsPage: TInputDirWizardPage;
  FreeLabel: TNewStaticText;
  OfferedModels: String;
  Failed: Boolean;

// The folder of the IAMule already installed, or '' if there is none.
function InstalledDir(): String;
begin
  Result := '';
  if RegQueryStringValue(HKCU, UninstallKey, 'InstallLocation', Result) then
    if not FileExists(AddBackslash(Result) + 'iamule.exe') then
      Result := '';
end;

// Where IAMule is installed unless the user says otherwise.
function UsualDir(): String;
begin
  Result := ExpandConstant('{localappdata}\Programs\IAMule');
end;

// An installation is updated where it is, without questions.
function Updating(): Boolean;
begin
  Result := InstalledDir() <> '';
end;

function DefaultDir(Param: String): String;
begin
  Result := InstalledDir();
  if Result = '' then
    Result := UsualDir();
end;

// The first folder of models-dir.txt, or the usual one.
function CurrentModelsDir(): String;
var
  Lines: TArrayOfString;
begin
  Result := '';
  if LoadStringsFromFile(ExpandConstant('{userappdata}\iamule\models-dir.txt'), Lines) then
    if GetArrayLength(Lines) > 0 then
      Result := Trim(Lines[0]);
  if Result = '' then
    Result := ExpandConstant('{localappdata}\IAMule\models');
end;

// The free space of the disk the folder would be on, even if it is not there yet.
procedure ShowFreeSpace(Sender: TObject);
var
  Folder, Parent: String;
  Free, Total: Int64;
begin
  Folder := ModelsPage.Values[0];
  while (Folder <> '') and not DirExists(Folder) do
  begin
    Parent := ExtractFileDir(Folder);
    if Parent = Folder then
      Break;
    Folder := Parent;
  end;
  if (Folder <> '') and GetSpaceOnDisk64(Folder, Free, Total) then
    FreeLabel.Caption := FmtMessage(CustomMessage('FreeSpace'), [IntToStr(Free div 1073741824)])
  else
    FreeLabel.Caption := '';
end;

procedure InitializeWizard();
begin
  ModelsPage := CreateInputDirPage(wpSelectDir, CustomMessage('ModelsTitle'),
    CustomMessage('ModelsDescription'), CustomMessage('ModelsNote'), False, '');
  ModelsPage.Add('');
  OfferedModels := CurrentModelsDir();
  ModelsPage.Values[0] := OfferedModels;

  FreeLabel := TNewStaticText.Create(ModelsPage);
  FreeLabel.Parent := ModelsPage.Surface;
  FreeLabel.Top := ModelsPage.Edits[0].Top + ModelsPage.Edits[0].Height + ScaleY(8);
  ModelsPage.Edits[0].OnChange := @ShowFreeSpace;
  ShowFreeSpace(nil);
end;

// The firewall is offered until the rules exist, never to a silent run: it needs an
// administrator.
function AsksFirewall(): Boolean;
begin
  Result := not WizardSilent() and not FileExists(AddBackslash(WizardDirValue()) + 'firewall.txt');
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  if PageID = wpSelectTasks then
    Result := not AsksFirewall()
  else
    Result := Updating() and ((PageID = wpSelectDir) or (PageID = ModelsPage.ID));
end;

// The models folder as typed, with Windows separators.
function TypedModels(): String;
begin
  Result := Trim(ModelsPage.Values[0]);
  StringChangeEx(Result, '/', '\', True);
end;

// The models folder as typed, made a full Windows path without `..`.
function ModelsFolder(): String;
begin
  Result := RemoveBackslashUnlessRoot(ExpandFileName(TypedModels()));
end;

// A quoted argument: a final backslash would escape the closing quote.
function Quoted(Value: String): String;
begin
  if (Value <> '') and (Value[Length(Value)] = '\') then
    Value := Value + '\';
  Result := '"' + Value + '"';
end;

// Runs install.ps1 with these parameters; False if it did not end well.
function RunInstaller(Script, Parameters: String; var Code: Integer): Boolean;
begin
  Result := Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    '-NoProfile -ExecutionPolicy Bypass -File ' + Quoted(Script) + Parameters, '',
    SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
end;

// Asks install.ps1 -Check, where the rules are, whether the folders can be used, and says
// why not. A check that cannot run lets the wizard go on: installing checks them again.
function FoldersTaken(Parameters: String): Boolean;
var
  ResultFile, Problem: String;
  Lines: TArrayOfString;
  Code: Integer;
begin
  Result := True;
  ExtractTemporaryFile('install.ps1');
  ResultFile := ExpandConstant('{tmp}\check.txt');
  DeleteFile(ResultFile);
  if RunInstaller(ExpandConstant('{tmp}\install.ps1'),
    ' -Check -ResultFile ' + Quoted(ResultFile) + Parameters, Code) then
    Exit;
  if not LoadStringsFromFile(ResultFile, Lines) or (GetArrayLength(Lines) = 0) then
    Exit;
  Problem := Lines[0];
  if Problem = 'inside-program' then
    Problem := CustomMessage('ModelsInside')
  else if Problem = 'not-a-folder' then
    Problem := CustomMessage('NotAFolder')
  else if Copy(Problem, 1, 6) = 'taken ' then
    Problem := FmtMessage(CustomMessage('ProgramTaken'), [Copy(Problem, 7, Length(Problem))]);
  MsgBox(Problem, mbError, MB_OK);
  Result := False;
end;

// The folders are checked as they are chosen, while they can still be corrected.
function NextButtonClick(CurPageID: Integer): Boolean;
var
  Models: String;
begin
  Result := True;
  if CurPageID = wpSelectDir then
    Result := FoldersTaken(' -InstallDir ' + Quoted(WizardDirValue()))
  else if CurPageID = ModelsPage.ID then
  begin
    Models := TypedModels();
    // A quote would end the argument install.ps1 is given.
    if (Length(Models) < 3) or (Pos('"', Models) > 0) or
      ((Copy(Models, 2, 2) <> ':\') and (Copy(Models, 1, 2) <> '\\')) then
    begin
      MsgBox(CustomMessage('FullPath'), mbError, MB_OK);
      Result := False;
    end
    else
      Result := FoldersTaken(' -InstallDir ' + Quoted(WizardDirValue()) +
        ' -ModelsDir ' + Quoted(ModelsFolder()));
  end;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo,
  MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
var
  Models: String;
begin
  if Updating() then
    Models := CurrentModelsDir()
  else
    Models := ModelsFolder();
  Result := SetupMessage(msgReadyMemoDir) + NewLine + Space + WizardDirValue() + NewLine + NewLine +
    CustomMessage('ModelsTitle') + ':' + NewLine + Space + Models;
  if AsksFirewall() and WizardIsTaskSelected('firewall') then
    Result := Result + NewLine + NewLine + CustomMessage('FirewallSummary');
end;

// Runs the command install.ps1 wrote, elevated from this window so that the prompt shows
// in front. Refused, IAMule stays installed and the app says if nobody can connect.
procedure AddFirewallRules(CommandFile: String);
var
  Command: TArrayOfString;
  Code: Integer;
begin
  if not LoadStringsFromFile(CommandFile, Command) or (GetArrayLength(Command) = 0) then
    Exit;
  if (Command[0] <> '') and ShellExec('runas', ExpandConstant('{sys}\cmd.exe'), '/d /c ' + Command[0],
    '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0) then
    SaveStringToFile(AddBackslash(WizardDirValue()) + 'firewall.txt', 'IAMule', False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Parameters, ResultFile, CommandFile: String;
  Outcome: TArrayOfString;
  Code: Integer;
begin
  if CurStep <> ssPostInstall then
    Exit;
  WizardForm.StatusLabel.Caption := CustomMessage('Installing');
  ResultFile := ExpandConstant('{tmp}\result.txt');
  CommandFile := ExpandConstant('{tmp}\firewall.txt');
  Parameters := ' -NoLaunch -InstallDir ' +
    Quoted(WizardDirValue()) + ' -ResultFile ' + Quoted(ResultFile);
  if not Updating() then
  begin
    // Only a folder the user changed is written: the pointer may list several.
    if CompareText(Trim(ModelsPage.Values[0]), OfferedModels) <> 0 then
      Parameters := Parameters + ' -ModelsDir ' + Quoted(ModelsFolder());
  end;
  if AsksFirewall() and WizardIsTaskSelected('firewall') then
    Parameters := Parameters + ' -FirewallCommandFile ' + Quoted(CommandFile);
  Failed := not RunInstaller(ExpandConstant('{tmp}\payload\install.ps1'), Parameters, Code);
  if Failed then
  begin
    if not LoadStringsFromFile(ResultFile, Outcome) or (GetArrayLength(Outcome) = 0) then
    begin
      SetArrayLength(Outcome, 1);
      Outcome[0] := 'install.ps1: ' + IntToStr(Code);
    end;
    SuppressibleMsgBox(CustomMessage('Failed') + #13#10#13#10 + Outcome[0], mbCriticalError, MB_OK, IDOK);
  end
  else
    AddFirewallRules(CommandFile);
end;

function Succeeded(): Boolean;
begin
  Result := not Failed;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpFinished) and Failed then
  begin
    WizardForm.FinishedHeadingLabel.Caption := CustomMessage('FailedHeading');
    WizardForm.FinishedLabel.Caption := CustomMessage('FailedLabel');
  end;
end;

function GetCustomSetupExitCode(): Integer;
begin
  if Failed then
    Result := 1
  else
    Result := 0;
end;
