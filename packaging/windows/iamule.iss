; setup.exe: the "Next, Next" installer of IAMule. It only asks; installing is install.ps1's
; job, so that there is one "Installed apps" entry, one uninstaller and the same updates as
; with the zip. Per user: an administrator is asked for only for the firewall rules.
;
; Built by build-setup.ps1 (Inno Setup 6.7 or later):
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

; The background of theme.slint, dark.
#define Background "#111318"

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
; Always dark, with the app's colours (theme.slint), as the app starts.
WizardStyle=modern dark hidebevels includetitlebar
WizardBackColor={#Background}
WizardSmallImageFile=..\..\assets\icon\png\iamule-64.png,..\..\assets\icon\png\iamule-128.png,..\..\assets\icon\png\iamule-256.png
WizardSmallImageBackColor={#Background}
Compression=lzma2
OutputBaseFilename=iamule-{#AppVersion}-windows-{#Arch}-setup

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[Messages]
en.WelcomeLabel1=Hi, I am the IAMule mule
es.WelcomeLabel1=Hola, soy la mula de IAMule
en.WelcomeLabel2=I am going to install IAMule {#AppVersion} on your computer. It is quick and I do not touch your models.
es.WelcomeLabel2=Voy a instalar IAMule {#AppVersion} en tu equipo. Tardo poco y no toco tus modelos.
; The Spanish that comes with Inno is formal; the app is not.
es.ClickNext=Pulsa Siguiente para continuar, o Cancelar para salir.
es.WizardSelectDir=Carpeta del programa
es.SelectDirDesc=¿Dónde instalo IAMule?
es.SelectDirLabel3=IAMule se instalará en esta carpeta.
es.SelectDirBrowseLabel=Pulsa Siguiente para continuar, o Examinar para elegir otra.
en.WizardSelectTasks=Options
es.WizardSelectTasks=Opciones
en.SelectTasksDesc=How do you want IAMule to work?
es.SelectTasksDesc=¿Cómo quieres que funcione IAMule?
en.SelectTasksLabel2=Untick what you do not want. You can change it later.
es.SelectTasksLabel2=Quita lo que no quieras. Puedes cambiarlo más adelante.
es.WizardReady=Resumen
es.ReadyLabel1=Todo listo para instalar IAMule.
es.ReadyLabel2a=Pulsa Instalar para empezar, o Atrás si quieres cambiar algo.
es.ReadyLabel2b=Pulsa Instalar para empezar.
es.InstallingLabel=Espera un momento mientras instalo IAMule.
es.ClickFinish=Pulsa Finalizar para terminar.
en.FinishedHeadingLabel=Done!
es.FinishedHeadingLabel=¡Listo!
en.FinishedLabelNoIcons=IAMule is installed.
es.FinishedLabelNoIcons=IAMule ya está instalado.
en.FinishedLabel=IAMule is installed.
es.FinishedLabel=IAMule ya está instalado.

[CustomMessages]
en.ModelsTitle=Models folder
es.ModelsTitle=Carpeta de los modelos
en.ModelsDescription=Where should the models be kept?
es.ModelsDescription=¿Dónde se guardan los modelos?
en.ModelsNote=Models take several GB each. Those you already have are not moved or copied.
es.ModelsNote=Cada modelo ocupa varios GB. Los que ya tienes no se mueven ni se copian.
en.FreeSpace=Free space: %1 GB
es.FreeSpace=Espacio libre: %1 GB
en.FirewallTask=Allow other nodes to connect (firewall rule; asks for an administrator)
es.FirewallTask=Permitir que otros nodos se conecten (cortafuegos; pide administrador)
en.FirewallGroup=Network:
es.FirewallGroup=Red:
en.StartTask=Start IAMule with Windows, in the background
es.StartTask=Arrancar IAMule con Windows, en segundo plano
en.StartGroup=Start:
es.StartGroup=Inicio:
en.StartSummary=Start: with Windows, in the background
es.StartSummary=Inicio: con Windows, en segundo plano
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
en.DoingStop=Closing IAMule
es.DoingStop=Cerrando IAMule
en.DoingCopy=Copying files
es.DoingCopy=Copiando archivos
en.DoingShortcuts=Creating the shortcuts
es.DoingShortcuts=Creando los accesos directos
en.DoingFirewall=Allowing other nodes in the firewall
es.DoingFirewall=Dando paso a los otros nodos en el cortafuegos
en.Failed=IAMule could not be installed:
es.Failed=No se ha podido instalar IAMule:
en.FailedHeading=IAMule was not installed
es.FailedHeading=IAMule no se ha instalado
en.FailedLabel=Fix what the message said and run this installer again.
es.FailedLabel=Corrige lo que decía el mensaje y vuelve a ejecutar el instalador.

en.StepWelcome=Welcome
es.StepWelcome=Bienvenida
es.LaunchProgram=Abrir %1
en.StepProgram=Program folder
es.StepProgram=Carpeta del programa
en.StepModels=Models folder
es.StepModels=Carpeta de los modelos
en.StepOptions=Options
es.StepOptions=Opciones
en.StepReady=Summary
es.StepReady=Resumen
en.StepCopy=Copying files
es.StepCopy=Copiar archivos
en.StepDone=Done
es.StepDone=Listo

[Tasks]
Name: "firewall"; Description: "{cm:FirewallTask}"; GroupDescription: "{cm:FirewallGroup}"; Check: AsksFirewall
Name: "start"; Description: "{cm:StartTask}"; GroupDescription: "{cm:StartGroup}"; Check: AsksStart

[Files]
; The mule of each page, drawn 1300 wide: twice its size on a screen at 100 %.
Source: "images\*.png"; Flags: dontcopy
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

const
  // The list on the left, in the app's colours ($BBGGRR).
  SidebarColor = $120E0C;
  TextColor = $EEE8E6;
  MutedColor = $A0908B;
  AccentColor = $FF8C4F;
  OkColor = $80DE4A;
  BadColor = $8571FB;
  // The steps: the pages, installing, and the end.
  StepWelcome = 0;
  StepProgram = 1;
  StepModels = 2;
  StepOptions = 3;
  StepReady = 4;
  StepCopy = 5;
  StepDone = 6;

  // The netsh lines of firewall.ps1: %1 is netsh, %2 the program.
  FirewallDelete = '%1 advfirewall firewall delete rule name=all program="%2"';
  FirewallAdd = '%1 advfirewall firewall add rule name="IAMule" dir=in action=allow program="%2" enable=yes profile=domain,private,public';

  // The height a window can have without its frame, past the taskbar.
  SM_CYFULLSCREEN = 17;

function GetSystemMetrics(Index: Integer): Integer;
  external 'GetSystemMetrics@user32.dll stdcall';

var
  StepMarks, StepLabels: array[0..StepDone] of TNewStaticText;
  // Which steps this run has, decided before installing changes what it depends on.
  StepShown: array[0..StepDone] of Boolean;
  FailedStep: Integer;
  // The mule over the pages, and the drawing it shows.
  Picture: TBitmapImage;
  PictureName: String;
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

// The firewall is offered until the rules exist, never to a silent run: it needs an
// administrator.
function AsksFirewall(): Boolean;
begin
  Result := not WizardSilent() and not FileExists(AddBackslash(WizardDirValue()) + 'firewall.txt');
end;

function AddsFirewall(): Boolean;
begin
  Result := AsksFirewall() and WizardIsTaskSelected('firewall');
end;

// Starting with Windows is asked once: install.ps1 leaves the marker. A silent run turns it
// on, as install.ps1 does by itself.
function AsksStart(): Boolean;
begin
  Result := not WizardSilent() and not FileExists(ExpandConstant('{userappdata}\iamule\autostart-set'));
end;

// An update asks nothing, the options only once.
procedure PlanSteps();
var
  I: Integer;
begin
  for I := 0 to StepDone do
    StepShown[I] := True;
  StepShown[StepProgram] := not Updating();
  StepShown[StepModels] := StepShown[StepProgram];
  StepShown[StepOptions] := AsksFirewall() or AsksStart();
end;

// Shows one of the drawings of images\ over the pages.
procedure ShowPicture(Name: String);
begin
  if Name = PictureName then
    Exit;
  PictureName := Name;
  ExtractTemporaryFile(Name + '.png');
  Picture.PngImage.LoadFromFile(ExpandConstant('{tmp}\') + Name + '.png');
end;

// Draws the list with `Step` under way: done before it, pending after.
procedure ShowStep(Step: Integer);
var
  I, MarkColor, LabelColor: Integer;
  Mark: String;
begin
  for I := 0 to StepDone do
  begin
    Mark := #$25CB;
    MarkColor := MutedColor;
    LabelColor := MutedColor;
    if not StepShown[I] then
      Mark := #$2013
    else if I = FailedStep then
    begin
      Mark := #$2717;
      MarkColor := BadColor;
      LabelColor := TextColor;
    end
    else if (I < Step) or (Step = StepDone) then
    begin
      Mark := #$2713;
      MarkColor := OkColor;
      LabelColor := TextColor;
    end
    else if I = Step then
    begin
      Mark := #$25CF;
      MarkColor := AccentColor;
      LabelColor := TextColor;
    end;
    StepMarks[I].Caption := Mark;
    StepMarks[I].Font.Color := MarkColor;
    StepLabels[I].Font.Color := LabelColor;
    if I = Step then
      StepLabels[I].Font.Style := [fsBold]
    else
      StepLabels[I].Font.Style := [];
  end;
  case Step of
    StepWelcome: ShowPicture('hello');
    StepProgram, StepModels: ShowPicture('home');
    StepOptions: ShowPicture('net');
    StepReady, StepCopy: ShowPicture('load');
    StepDone: ShowPicture('done');
  end;
  WizardForm.Refresh();
end;

function NewStepText(Parent: TWinControl; Left, Top, Width: Integer): TNewStaticText;
begin
  Result := TNewStaticText.Create(WizardForm);
  Result.Parent := Parent;
  // Its own colour, not the dark style's.
  Result.StyleElements := [seClient, seBorder];
  Result.AutoSize := False;
  Result.Left := Left;
  Result.Top := Top;
  Result.Width := Width;
  Result.Height := ScaleY(18);
end;

// The first and the last page, without the picture Inno puts at their left.
procedure WidenPage(Inno: TBitmapImage; Labels: array of TNewStaticText);
var
  I, Shift: Integer;
begin
  Inno.Visible := False;
  for I := 0 to GetArrayLength(Labels) - 1 do
  begin
    Shift := Labels[I].Left - ScaleX(28);
    Labels[I].Left := Labels[I].Left - Shift;
    Labels[I].Width := Labels[I].Width + Shift;
  end;
end;

// The window grows to the left of the pages by the width of the list, and up by the height
// of the picture.
procedure AddSidebar();
var
  Side: TPanel;
  I, Width, High, Top: Integer;
  Names: array[0..StepDone] of String;
begin
  Width := ScaleX(190);
  WizardForm.ClientWidth := WizardForm.ClientWidth + Width;
  WizardForm.Left := WizardForm.Left - Width div 2;
  // Anchored to both sides, these grew with the window: move them past the list.
  WizardForm.OuterNotebook.Left := Width;
  WizardForm.OuterNotebook.Width := WizardForm.OuterNotebook.Width - Width;
  WizardForm.Bevel.Left := Width;
  WizardForm.Bevel.Width := WizardForm.Bevel.Width - Width;

  High := (WizardForm.ClientWidth - Width) * 420 div 1300;
  // On a small screen, or one scaled a lot, the buttons come before the picture.
  if WizardForm.ClientHeight + High - ScaleY(90) > GetSystemMetrics(SM_CYFULLSCREEN) then
    High := 0;
  // The pages have room to spare: the window grows by less than the picture.
  if High > 0 then
  begin
    WizardForm.ClientHeight := WizardForm.ClientHeight + High - ScaleY(90);
    WizardForm.Top := WizardForm.Top - (High - ScaleY(90)) div 2;
  end;
  WizardForm.OuterNotebook.Top := High;
  WizardForm.OuterNotebook.Height := WizardForm.OuterNotebook.Height - High;
  Picture := TBitmapImage.Create(WizardForm);
  Picture.Parent := WizardForm;
  Picture.Stretch := True;
  Picture.SetBounds(Width, 0, WizardForm.ClientWidth - Width, High);
  Picture.Anchors := [akLeft, akTop, akRight];
  WizardForm.WizardSmallBitmapImage.Visible := False;
  WidenPage(WizardForm.WizardBitmapImage, [WizardForm.WelcomeLabel1, WizardForm.WelcomeLabel2]);
  WidenPage(WizardForm.WizardBitmapImage2, [WizardForm.FinishedHeadingLabel, WizardForm.FinishedLabel]);
  WizardForm.RunList.Width := WizardForm.RunList.Width + WizardForm.RunList.Left - ScaleX(28);
  WizardForm.RunList.Left := ScaleX(28);

  Side := TPanel.Create(WizardForm);
  Side.Parent := WizardForm;
  Side.StyleElements := [seBorder];
  Side.ParentBackground := False;
  Side.BevelOuter := bvNone;
  Side.Color := SidebarColor;
  Side.SetBounds(0, 0, Width, WizardForm.ClientHeight);
  Side.Anchors := [akLeft, akTop, akBottom];

  Names[StepWelcome] := 'StepWelcome';
  Names[StepProgram] := 'StepProgram';
  Names[StepModels] := 'StepModels';
  Names[StepOptions] := 'StepOptions';
  Names[StepReady] := 'StepReady';
  Names[StepCopy] := 'StepCopy';
  Names[StepDone] := 'StepDone';
  Top := ScaleY(24);
  for I := 0 to StepDone do
  begin
    StepMarks[I] := NewStepText(Side, ScaleX(16), Top, ScaleX(18));
    StepLabels[I] := NewStepText(Side, ScaleX(40), Top, Width - ScaleX(46));
    StepLabels[I].Caption := CustomMessage(Names[I]);
    Top := Top + ScaleY(28);
  end;
end;

procedure InitializeWizard();
begin
  FailedStep := -1;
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
  AddSidebar();
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  if PageID = wpSelectTasks then
    Result := not AsksFirewall() and not AsksStart()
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

// What install.ps1 -Steps says it is about to do.
procedure FollowStep(const S: String; const Error, FirstLine: Boolean);
begin
  if S = '##step stop' then
    WizardForm.FilenameLabel.Caption := CustomMessage('DoingStop')
  else if S = '##step copy' then
    WizardForm.FilenameLabel.Caption := CustomMessage('DoingCopy')
  else if S = '##step shortcuts' then
    WizardForm.FilenameLabel.Caption := CustomMessage('DoingShortcuts');
  WizardForm.Refresh();
end;

// Runs install.ps1 with these parameters; False if it did not end well.
function RunInstaller(Script, Parameters: String; var Code: Integer): Boolean;
begin
  Result := ExecAndLogOutput(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    '-NoProfile -ExecutionPolicy Bypass -File ' + Quoted(Script) + Parameters, '',
    SW_HIDE, ewWaitUntilTerminated, Code, @FollowStep) and (Code = 0);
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
  if AddsFirewall() then
    Result := Result + NewLine + NewLine + CustomMessage('FirewallSummary');
  if AsksStart() and WizardIsTaskSelected('start') then
    Result := Result + NewLine + NewLine + CustomMessage('StartSummary');
end;

// The netsh commands of firewall.ps1 (Get-FirewallCommand), built here: what runs as
// administrator must not come from a file that another program of the user can rewrite.
// Empty for a folder with a `%`: cmd would expand %NAME% even inside quotes.
function FirewallCommand(): String;
var
  Netsh, Folder, Node, Gpu, Removing, Adding: String;
begin
  Result := '';
  Folder := RemoveBackslash(WizardDirValue());
  if Pos('%', Folder) > 0 then
    Exit;
  Netsh := ExpandConstant('{sys}\netsh.exe');
  Node := Folder + '\iamule.exe';
  Gpu := Folder + '\iamule-cuda12.exe';
  Removing := FmtMessage(FirewallDelete, [Netsh, Node]) + ' & ' + FmtMessage(FirewallDelete, [Netsh, Gpu]);
  Adding := FmtMessage(FirewallAdd, [Netsh, Node]) + ' && ' + FmtMessage(FirewallAdd, [Netsh, Gpu]);
  Result := Removing + ' & ' + Adding;
end;

// Elevated from this window so that the prompt shows in front. Refused, IAMule stays
// installed and the app says if nobody can connect.
function AddFirewallRules(): Boolean;
var
  Command: String;
  Code: Integer;
begin
  // Only the ticked box adds rules; no command is no rule.
  Result := False;
  if not AddsFirewall() then
    Exit;
  Command := FirewallCommand();
  if Command = '' then
    Exit;
  Result := ShellExec('runas', ExpandConstant('{sys}\cmd.exe'), '/d /c ' + Command,
    '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
  if Result then
    SaveStringToFile(AddBackslash(WizardDirValue()) + 'firewall.txt', 'IAMule', False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Parameters, ResultFile: String;
  Outcome: TArrayOfString;
  Code: Integer;
begin
  if CurStep <> ssPostInstall then
    Exit;
  WizardForm.StatusLabel.Caption := CustomMessage('Installing');
  ResultFile := ExpandConstant('{tmp}\result.txt');
  Parameters := ' -NoLaunch -InstallDir ' +
    Quoted(WizardDirValue()) + ' -ResultFile ' + Quoted(ResultFile);
  if not Updating() then
  begin
    // Only a folder the user changed is written: the pointer may list several.
    if CompareText(Trim(ModelsPage.Values[0]), OfferedModels) <> 0 then
      Parameters := Parameters + ' -ModelsDir ' + Quoted(ModelsFolder());
  end;
  if AsksStart() and not WizardIsTaskSelected('start') then
    Parameters := Parameters + ' -NoAutostart';
  PlanSteps();
  ShowStep(StepCopy);
  Failed := not RunInstaller(ExpandConstant('{tmp}\payload\install.ps1'), Parameters + ' -Steps', Code);
  if Failed then
  begin
    if not LoadStringsFromFile(ResultFile, Outcome) or (GetArrayLength(Outcome) = 0) then
    begin
      SetArrayLength(Outcome, 1);
      Outcome[0] := 'install.ps1: ' + IntToStr(Code);
    end;
    FailedStep := StepCopy;
    ShowStep(StepCopy);
    SuppressibleMsgBox(CustomMessage('Failed') + #13#10#13#10 + Outcome[0], mbCriticalError, MB_OK, IDOK);
  end
  else if AddsFirewall() then
  begin
    WizardForm.FilenameLabel.Caption := CustomMessage('DoingFirewall');
    if not AddFirewallRules() then
      FailedStep := StepOptions;
  end;
end;

function Succeeded(): Boolean;
begin
  Result := not Failed;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID <> wpFinished then
    PlanSteps();
  if CurPageID = wpWelcome then
    ShowStep(StepWelcome)
  else if CurPageID = wpSelectDir then
    ShowStep(StepProgram)
  else if CurPageID = ModelsPage.ID then
    ShowStep(StepModels)
  else if CurPageID = wpSelectTasks then
    ShowStep(StepOptions)
  else if CurPageID = wpReady then
    ShowStep(StepReady)
  // Unpacking the files, which can take a while.
  else if (CurPageID = wpPreparing) or (CurPageID = wpInstalling) then
    ShowStep(StepCopy)
  // A failure stays marked where it happened.
  else if (CurPageID = wpFinished) and not Failed then
    ShowStep(StepDone);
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
