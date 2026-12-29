<powershell>
# userdata.ps1: user data for a fresh Windows Server 2022 instance that is to be gate 5b's builder.
# A shutdown after 6 h whatever happens, the OpenSSH server with the public key below (replace
# __PUBKEY__) for Administrator, PowerShell as the ssh shell. C:\ready.txt appears when it is done.
shutdown.exe /s /t 21600 /c "davros gate 5b builder dead-man"
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Set-Service -Name sshd -StartupType Automatic
Start-Service sshd
New-ItemProperty -Path "HKLM:\SOFTWARE\OpenSSH" -Name DefaultShell -Value "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" -PropertyType String -Force
$k = "__PUBKEY__"
Set-Content -Path "C:\ProgramData\ssh\administrators_authorized_keys" -Value $k -Encoding ascii
icacls.exe "C:\ProgramData\ssh\administrators_authorized_keys" /inheritance:r /grant "Administrators:F" /grant "SYSTEM:F"
New-NetFirewallRule -Name sshd -DisplayName "OpenSSH Server" -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -ErrorAction SilentlyContinue
New-Item -ItemType File -Path C:\ready.txt -Force
</powershell>
<persist>false</persist>
