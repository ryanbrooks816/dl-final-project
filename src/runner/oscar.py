"""Connect to Oscar, run shell commands, and copy files from the notebook."""

from __future__ import annotations

import base64
import getpass
import shlex
import socket
import stat
from pathlib import Path, PurePosixPath

import paramiko


def remote_command(root: str, command: str) -> str:
    """Base64-encode a shell script so SSH gateways cannot flatten newlines."""
    script = "export TERM=xterm\ncd " + shlex.quote(root) + " || exit\n" + command + "\n"
    encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return "printf %s " + shlex.quote(encoded) + " | base64 -d | bash -l"


class OscarSession:
    """Keep the Duo sign-in open while the notebook kernel is running."""

    def __init__(self, host: str, user: str, remote_root: str) -> None:
        self.host, self.user, self.root = host, user, remote_root
        self.transport = None

    def connect(self) -> None:
        """Authenticate once and reuse the connection across notebook cells."""
        if self.transport and self.transport.is_authenticated():
            print("Reusing authenticated session.")
            return
        if self.transport:
            self.transport.close()
        transport = paramiko.Transport(socket.create_connection((self.host, 22), timeout=20))
        try:
            transport.start_client(timeout=20)
            known = paramiko.HostKeys(str(Path.home() / ".ssh/known_hosts"))
            key = transport.get_remote_server_key()
            if not known.check(self.host, key):
                raise RuntimeError("Host key is unknown or changed; verify it with Brown before connecting.")

            def prompt(title, instructions, prompts):
                if title:
                    print(title)
                if instructions:
                    print(instructions)
                return [(input(text) if echo else getpass.getpass(text)) for text, echo in prompts]

            transport.auth_interactive(self.user, prompt)
            if not transport.is_authenticated():
                raise RuntimeError("Authentication did not complete")
            transport.set_keepalive(30)
            self.transport = transport
            print(f"Connected to {self.host} as {self.user}.")
        except BaseException:
            transport.close()
            raise

    def command(self, command: str) -> str:
        """Run a command from the remote project root and return its output."""
        if not self.transport or not self.transport.is_authenticated():
            raise RuntimeError("Run the connection cell first.")
        with self.transport.open_session(timeout=30) as channel:
            channel.settimeout(60)
            channel.set_combine_stderr(True)
            channel.exec_command(remote_command(self.root, command))
            output = channel.makefile("rb").read().decode("utf-8", errors="replace")
            code = channel.recv_exit_status()
        if code:
            raise RuntimeError(f"Remote command exited {code}:\n{output}")
        return output

    def sftp(self):
        if not self.transport or not self.transport.is_authenticated():
            raise RuntimeError("Run the connection cell first.")
        return paramiko.SFTPClient.from_transport(self.transport)

    def upload(self, local_root: Path | str, names: list[str]) -> None:
        """Copy project files to the same relative paths on Oscar."""
        with self.sftp() as sftp:
            for name in names:
                relative = PurePosixPath(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Upload paths must stay within the project")
                remote = str(PurePosixPath(self.root) / relative)
                sftp.put(str(Path(local_root) / name), remote)
        print(f"Uploaded {len(names)} files.")

    def download(self, remote_relative: str, local: Path | str) -> None:
        """Copy a file or directory from Oscar without following symlinks."""
        relative = PurePosixPath(remote_relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Download paths must stay within the project")
        with self.sftp() as sftp:

            def copy(remote: str, destination: Path) -> None:
                info = sftp.lstat(remote)
                if stat.S_ISLNK(info.st_mode):
                    raise ValueError("Refusing remote symlink download")
                if stat.S_ISDIR(info.st_mode):
                    destination.mkdir(parents=True, exist_ok=True)
                    for name in sftp.listdir(remote):
                        copy(remote + "/" + name, destination / name)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    sftp.get(remote, str(destination))

            copy(str(PurePosixPath(self.root) / relative), Path(local))
        print(f"Downloaded to {local}")

    def close(self) -> None:
        if self.transport:
            self.transport.close()
        print("Session closed. Submitted Slurm jobs continue.")

    def jobs(self, *job_ids: int | str) -> str:
        """Show the queue and Slurm accounting for any supplied job IDs."""
        queue = 'squeue -u "$USER"'
        if not job_ids:
            return self.command(queue)
        ids = ",".join(str(int(job)) for job in job_ids)
        return self.command(
            queue + "\nsacct -j " + ids + " -P --format=JobID,JobName,State%30,Elapsed,Timelimit,ExitCode"
        )

    def submit(self, script: str, *arguments: str, options=()) -> int:
        """Submit an existing project launcher and return its Slurm job ID."""
        path = PurePosixPath(script)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".slurm":
            raise ValueError("Supply a project-relative .slurm launcher.")
        command = shlex.join(["sbatch", "--parsable", *options, str(path), *map(str, arguments)])
        return int(self.command(command).strip().split(";")[0])
