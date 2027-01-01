# Security policy

## Supported versions

Only the latest release gets security fixes. Nodes of different network versions do not talk to each other, so please update when a new release is out.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Report it privately through GitHub: [Security → Report a vulnerability](https://github.com/dromeraarenas/iamule/security/advisories/new).

Include what you found, how to reproduce it (a hostile message, request or file is ideal) and what an attacker gains: crashing or exhausting a node, reading conversations, reaching the local API from a web page, running code, and so on.

You will get an answer within a week. Once a fix is released, the advisory is published with credit to you unless you prefer otherwise.

## Scope

IAMule is a public peer-to-peer network: anyone can run a node. These are in scope:

- **The node** (`iamule`) against malicious peers: crashes, panics, unbounded memory or VRAM, starving other users, quota bypass, model pieces that are not verified.
- **The local API and panel** (`127.0.0.1`) against web pages and other machines: CORS, `Origin` and `Host` checks, agent keys, and the per-installation local token (`local.token`) that the app and the panel send to speak as the panel. Agent keys and settings are only given to requests that carry that token, readable only by your user: being on this PC is not enough.
- **Tool calls sent to agents:** IAMule asks you before handing your agent an order it does not recognise as reading. In scope: a call that writes, deletes, runs or goes to the internet and reaches the agent without being allowed; an answer or a web page that can allow it; a path that leaves an allowed folder; and a window or terminal question that hides or disguises part of the order.
- **Who receives a question:** with *Only this PC* or *Only my groups* (`iamule_scope`), the question and what is computed from it go to this PC and, with the second, to those of the groups that are on. In scope: anything that sends them elsewhere, lets an agent widen the level or add a PC to a group, or gets a PC that is not listed to be treated as one that is.
- **The desktop app** (`iamule-app`): the chat, the optional web search (prompt injection from web pages), and anything that would open or run something by itself.
- **Updates** (the app's "Update to X.Y.Z" and `iamule update`): anything that would make them install a file the release key did not sign, download from somewhere else than this project's GitHub releases, or write outside the program's folder.

## Known limits

These are how IAMule works today. Keep them in mind; they are not news to us.

- **Whoever answers can read the conversation**, with the files, web results and hardware line that go with it. So can the node that runs the first layers of the model. With the whole network, the default, that is a stranger. Do not send anything you would not hand to a stranger.
- **Limiting who receives a question relies on your own PCs.** One of them that runs a modified IAMule, or is compromised, can read the conversation and pass it on. Model downloads still use the network, others can see which model your PC uses, and a connected program can send data on its own.
- **Anyone can run a node.** An answer can be wrong or deliberately altered. IAMule checks part of the work of other nodes, not all of it.
- **Dishonest nodes can get in the way.** A node believes much of what others say about themselves, within limits: they can make the network slower, keep its memory busy or sway which model it picks.
- **Your user account is the boundary.** Chats are saved unencrypted, and any program running as you can read them, your keys and the local token.
- **Other users of your PC** can ask the local API questions without a key unless you turn on "Only agents with a key".
- **`--http` is not encrypted.** Serve the API on another address only on a network you trust.
- **Local only covers your own node.** Another PC on your network with the internet on can take the computation outside.
- **What the model writes is untrusted.** A saved file is exactly what it wrote: look before you open or run it.
- **Asking before a tool call is not a sandbox.** Calls are judged by their name and arguments, and the lists of secrets and settings that always ask are not complete. Only `tool_calls` are covered, not an agent that applies the text of an answer. Allowing changes in a folder and then running something there runs whatever was written, and other programs (the editor, git, a server that is running) may run it without IAMule asking. What an agent reads goes back to whoever answers. Any program running as you can answer the question, and it can be turned off per agent.
- **The app and the panel do not check which program answers on the local port.** On a PC shared with other accounts, use IAMule only if you trust them.
- **The Windows installer is not code-signed**, so Windows warns of an unknown publisher.

## Updates and release signing

- **The check reveals your IP address to GitHub.** When "Check for updates" is on (the default), the app asks `api.github.com` for the latest release when it starts and at most once a day; with it off, the app makes no request at all. A peer announcing a newer version only makes the app ask GitHub sooner (at most once every six hours, and once per version announced): nothing is downloaded from what a peer says.
- **Signed releases.** From 0.12.0 on, each release's `SHA256SUMS` is signed with [minisign](https://jedisct1.github.io/minisign/) 2 (SLH-DSA-SHA2-128s, post-quantum) into `SHA256SUMS.sig`. The secret key is kept only on the maintainer's PC (never in the repository, CI or GitHub secrets). The public key, compiled into the app, is `U0w6RS5NoyB1L/SjXdXMAt2ti49P7QhkSYtxm5b5Tmk3y2cXYd5neitQ` (key ID `2F7520A34D2E453A`).
- **What the app checks before installing.** It builds the download URLs itself (`https://github.com/dromeraarenas/iamule/releases/download/vX.Y.Z/…`), checks the signature of `SHA256SUMS` before believing any hash in it, checks that the signature's trusted comment names that very release (`IAMule vX.Y.Z SHA256SUMS`, so the list of a release candidate, whose archives have the same names, is never accepted for the final release), and checks the archive's SHA-256 against the list as it downloads it. It downloads and extracts into a folder only your user can write (your temp folder on Windows; a `0700` folder of your cache elsewhere, checked to be yours and not a link), extracts nothing that would land outside it (no hard links, no links out of their folder), and starts the installer only after all of that. Without a valid signature nothing is installed, and the app says why. It does not update while running as administrator or root.
- **Accepted limit: an old release.** The signature proves a list is the maintainer's for the release it names, not that it is the newest one. Someone who controls what GitHub serves (or a TLS man in the middle the system trusts) could keep answering with an older signed release, so the app never learns of a newer one (a *freeze*), but cannot make it install anything unsigned, older than what is installed, or of another release than the one it asked for.

Out of scope: what the model answers (it can be wrong or be talked into anything), and attacks that already need control of your user account on your own PC. IAMule itself runs no tool but the optional web search; an agent or editor that uses its API does run the tool calls the model asks for, and those answers are computed on other people's computers. IAMule asks you before handing over an order it does not recognise as reading, but it cannot know whether an answer is honest: give such a client only the permissions you would give a stranger's suggestions.
