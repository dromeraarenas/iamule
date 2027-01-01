//! The PCs their owner counts as their own, in groups. A question of the level "my
//! PCs" may reach those of the groups that are on; this node answers the closed
//! questions of those of every group, on or off.
//!
//! Kept beside the identity and read again at every question, so that a PC taken
//! off a group is off from the next one.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use iamule_control::Level;
use iamule_net::{MAX_SCOPE_PEERS, PeerId, Scope};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::warn;

/// The most different PCs listed: a scope also names this PC's node.
pub const MAX_OWN_PEERS: usize = MAX_SCOPE_PEERS - 1;

/// The most groups.
pub const MAX_GROUPS: usize = 16;

/// Longest name of a PC or a group, in characters.
pub const MAX_PEER_NAME: usize = 64;

/// The file with the list, derived from the identity of this machine.
pub fn file(identity: &Path) -> PathBuf {
    identity.with_extension("own")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnPeer {
    /// The code of its node: its peer id.
    pub id: String,
    pub name: String,
    pub added: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnGroup {
    pub id: u64,
    /// Empty for the one a list without groups is read as.
    pub name: String,
    /// Whether the questions of this PC may go to its PCs.
    pub on: bool,
    pub peers: Vec<OwnPeer>,
}

/// The file as written. An earlier version wrote only the array of PCs.
#[derive(Deserialize)]
struct Stored {
    groups: Vec<OwnGroup>,
}

/// Why a change to the list was not made.
#[derive(Debug, PartialEq, Eq)]
pub enum AddError {
    BadId,
    /// The code of this PC.
    Own,
    Duplicate,
    Full,
    BadName,
    NoGroup,
    ManyGroups,
    /// The list could not be read or written.
    File(String),
}

fn unusable(why: anyhow::Error) -> AddError {
    AddError::File(format!("{why:#}"))
}

/// The group a list without groups is, and the one made when there is none.
fn first_group(peers: Vec<OwnPeer>) -> OwnGroup {
    OwnGroup {
        id: 1,
        name: String::new(),
        on: true,
        peers,
    }
}

/// The groups in `file`; with no file there are none.
pub fn read(file: &Path) -> Result<Vec<OwnGroup>> {
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).context("reading it"),
    };
    let value: serde_json::Value = serde_json::from_str(&text)?;
    let groups = if value.is_array() {
        let peers: Vec<OwnPeer> = serde_json::from_value(value)?;
        match peers.is_empty() {
            true => Vec::new(),
            false => vec![first_group(peers)],
        }
    } else {
        serde_json::from_value::<Stored>(value)?.groups
    };
    anyhow::ensure!(groups.len() <= MAX_GROUPS, "too many groups");
    anyhow::ensure!(distinct(&groups).len() <= MAX_OWN_PEERS, "too many PCs");
    Ok(groups)
}

/// The PCs of `groups`, each once.
pub fn distinct(groups: &[OwnGroup]) -> Vec<&OwnPeer> {
    let mut seen = BTreeSet::new();
    (groups.iter().flat_map(|group| &group.peers))
        .filter(|peer| seen.insert(peer.id.as_str()))
        .collect()
}

/// The peer ids of the groups `wanted`. A damaged file lists none.
fn ids_where(file: &Path, wanted: impl Fn(&OwnGroup) -> bool) -> BTreeSet<PeerId> {
    let groups = read(file).unwrap_or_else(|why| {
        warn!(
            "the list of own PCs {} could not be read ({why:#}): no PC is taken as listed",
            file.display()
        );
        Vec::new()
    });
    (groups.iter().filter(|group| wanted(group)))
        .flat_map(|group| &group.peers)
        .filter_map(|peer| peer.id.parse().ok())
        .collect()
}

/// The PCs that may ask this one: those of every group.
pub fn ids_of_all_groups(file: &Path) -> BTreeSet<PeerId> {
    ids_where(file, |_| true)
}

/// The PCs the questions of this one may go to: those of the groups that are on.
pub fn ids_of_groups_on(file: &Path) -> BTreeSet<PeerId> {
    ids_where(file, |group| group.on)
}

/// Who a question of `level` may reach: `me`, this PC's node, and at "my PCs"
/// the `listed` ones too.
pub(crate) fn scope_of(level: Level, listed: &BTreeSet<PeerId>, me: PeerId) -> Scope {
    match level {
        Level::Network => Scope::Everyone,
        Level::MyPcs => Scope::only(listed.iter().copied().chain([me])),
        Level::ThisPc => Scope::only([me]),
    }
}

/// What a question names as its model when it is not one: the secret of an invitation
/// is its only message, and whoever sends it is added to the list.
pub const JOIN_MODEL: &str = "iamule/join";
/// The random bytes of an invitation, written in hexadecimal.
const SECRET_BYTES: usize = 16;

/// How long an invitation stands.
const INVITE_SECS: u64 = 600;

/// The invitation to a group given last: whoever brings its secret joins it, once.
/// The secret itself is not kept.
#[derive(Serialize, Deserialize)]
struct Invite {
    hash: String,
    until: u64,
    /// Who used it: its answer may be lost, and it asks again.
    #[serde(default)]
    used_by: Option<String>,
    /// The group whoever uses it joins.
    #[serde(default)]
    group: u64,
}

/// Keeps the node and the API, two processes, from writing the list in `file` or its
/// invitations over what the other just wrote. Until dropped.
fn alone(file: &Path) -> Result<std::fs::File> {
    let lock = std::fs::File::create(file.with_extension("own.lock"))?;
    lock.lock()?;
    Ok(lock)
}

/// Beside the list in `file`.
fn invite_file(file: &Path) -> PathBuf {
    file.with_extension("invite")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn hash(secret: &str) -> String {
    hex(&Sha256::digest(secret.as_bytes()))
}

/// A new invitation to `group` (the first one if not said) of the list in `file`, in
/// place of the one before to that group: the code to paste on the other PC, which is
/// that of `me`, this PC's node, and a secret.
pub fn invite(file: &Path, group: Option<u64>, me: PeerId) -> Result<String, AddError> {
    let mut random = [0u8; SECRET_BYTES];
    getrandom::fill(&mut random).map_err(|e| AddError::File(format!("no random source: {e}")))?;
    let secret = hex(&random);
    let _alone = alone(file).map_err(unusable)?;
    let mut groups = read(file).map_err(unusable)?;
    let none = groups.is_empty();
    let at = place(&mut groups, group)?;
    if none {
        save(file, &groups).map_err(unusable)?;
    }
    let (group, now) = (groups[at].id, crate::unix_now());
    let mut invites = read_invites(file);
    invites.retain(|invite| invite.group != group && now < invite.until);
    invites.push(Invite {
        hash: hash(&secret),
        until: now + INVITE_SECS,
        used_by: None,
        group,
    });
    save_invites(file, &invites).map_err(unusable)?;
    Ok(format!("{me}-{secret}"))
}

/// Where the group `id` is, or the first one, which is made if there is none.
fn place(groups: &mut Vec<OwnGroup>, id: Option<u64>) -> Result<usize, AddError> {
    match id {
        Some(id) => (groups.iter().position(|group| group.id == id)).ok_or(AddError::NoGroup),
        None => {
            if groups.is_empty() {
                groups.push(first_group(Vec::new()));
            }
            Ok(0)
        }
    }
}

/// Whether `secret` is written as those of [`invite`]: anyone may send anything.
pub fn is_secret(secret: &str) -> bool {
    secret.len() == 2 * SECRET_BYTES && secret.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The PC a pasted code names and, if it is an invitation, its secret.
pub fn split_code(code: &str) -> (&str, Option<&str>) {
    match code.trim().split_once('-') {
        Some((id, secret)) => (id, Some(secret)),
        None => (code.trim(), None),
    }
}

/// Lists `peer`, which brought `secret`, in the group of the standing invitation with
/// that secret, which is used up. Whether `peer` is in that group.
pub fn accept(file: &Path, secret: &str, peer: PeerId, me: PeerId) -> bool {
    let (now, brought) = (crate::unix_now(), hash(secret));
    // A clock put back does not make it last longer.
    let stands = |i: &Invite| now < i.until && i.until <= now + INVITE_SECS && i.hash == brought;
    // Whoever brings none does not hold up the owner's changes to the list.
    if !read_invites(file).iter().any(stands) {
        return false;
    }
    let _alone = match alone(file) {
        Ok(alone) => alone,
        Err(e) => {
            warn!("an invitation could not be looked at: {e:#}");
            return false;
        }
    };
    let mut invites = read_invites(file);
    let Some(invite) = invites.iter_mut().find(|i| stands(i)) else {
        return false;
    };
    let joins = invite.group;
    // Its group may be gone since.
    let groups = read(file).unwrap_or_default();
    let Some(group) = groups.iter().find(|group| group.id == joins) else {
        return false;
    };
    if let Some(user) = &invite.used_by {
        // Not back in the group if it was taken off since.
        return *user == peer.to_string() && group.peers.iter().any(|p| p.id == *user);
    }
    // One that adds nobody is not used up: there may be room later.
    match with(file, Some(joins), &peer.to_string(), "", me) {
        Ok(_) | Err(AddError::Duplicate) => {}
        Err(why) => {
            warn!(%peer, ?why, "a PC with an invitation cannot be added");
            return false;
        }
    }
    invite.used_by = Some(peer.to_string());
    if let Err(e) = save_invites(file, &invites) {
        warn!("an invitation could not be used up: {e:#}");
        return false;
    }
    match add_alone(file, Some(joins), &peer.to_string(), "", me) {
        Ok(_) | Err(AddError::Duplicate) => true,
        Err(why) => {
            warn!(%peer, ?why, "a PC with an invitation was not added");
            false
        }
    }
}

/// The invitations to the groups of the list in `file`; none if they cannot be read.
fn read_invites(file: &Path) -> Vec<Invite> {
    (std::fs::read_to_string(invite_file(file)).ok())
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn save_invites(file: &Path, invites: &[Invite]) -> Result<()> {
    iamule_control::write_atomic(&invite_file(file), &serde_json::to_string(invites)?)
}

fn save(file: &Path, groups: &[OwnGroup]) -> Result<()> {
    let stored = serde_json::json!({ "groups": groups });
    iamule_control::write_atomic(file, &stored.to_string())
}

/// Lists the PC of code `id` as `name` in `group` (the first one if not said); `me`:
/// this PC's node. A damaged list is never written over.
pub fn add(
    file: &Path,
    group: Option<u64>,
    id: &str,
    name: &str,
    me: PeerId,
) -> Result<OwnPeer, AddError> {
    let _alone = alone(file).map_err(unusable)?;
    add_alone(file, group, id, name, me)
}

/// As [`add`], for who holds [`alone`] already.
fn add_alone(
    file: &Path,
    group: Option<u64>,
    id: &str,
    name: &str,
    me: PeerId,
) -> Result<OwnPeer, AddError> {
    let (mut groups, at, peer) = with(file, group, id, name, me)?;
    groups[at].peers.push(peer.clone());
    // A PC has one name, in however many groups it is.
    if !peer.name.is_empty() {
        call(&mut groups, &peer.id, &peer.name);
    }
    save(file, &groups).map_err(unusable)?;
    Ok(peer)
}

/// Why [`add`] would not list that PC, if it would not.
pub fn check(
    file: &Path,
    group: Option<u64>,
    id: &str,
    name: &str,
    me: PeerId,
) -> Result<(), AddError> {
    with(file, group, id, name, me).map(|_| ())
}

/// The list in `file`, the group [`add`] would add to and what it would put there.
fn with(
    file: &Path,
    group: Option<u64>,
    id: &str,
    name: &str,
    me: PeerId,
) -> Result<(Vec<OwnGroup>, usize, OwnPeer), AddError> {
    let id: PeerId = id.trim().parse().map_err(|_| AddError::BadId)?;
    if id == me {
        return Err(AddError::Own);
    }
    let name = name.trim();
    if name.chars().count() > MAX_PEER_NAME {
        return Err(AddError::BadName);
    }
    let mut groups = read(file).map_err(unusable)?;
    let at = place(&mut groups, group)?;
    let id = id.to_string();
    if groups[at].peers.iter().any(|peer| peer.id == id) {
        return Err(AddError::Duplicate);
    }
    let listed = distinct(&groups);
    let known = listed.iter().find(|peer| peer.id == id);
    if known.is_none() && listed.len() >= MAX_OWN_PEERS {
        return Err(AddError::Full);
    }
    let name = match known {
        Some(known) if name.is_empty() => known.name.clone(),
        _ => name.to_string(),
    };
    let peer = OwnPeer {
        id,
        name,
        added: crate::unix_now(),
    };
    Ok((groups, at, peer))
}

/// Gives the PC `id` that name in every group it is in.
fn call(groups: &mut [OwnGroup], id: &str, name: &str) {
    let peers = groups.iter_mut().flat_map(|group| &mut group.peers);
    for peer in peers.filter(|peer| peer.id == id) {
        peer.name = name.to_string();
    }
}

/// Calls the listed PC `id` by `name`.
pub fn rename(file: &Path, id: &str, name: &str) -> Result<()> {
    let _alone = alone(file)?;
    let mut groups = read(file)?;
    call(&mut groups, id, name.trim());
    save(file, &groups)
}

/// Takes `id` off `group`, or off every group; `false`: it was not there.
pub fn remove(file: &Path, group: Option<u64>, id: &str) -> Result<bool, AddError> {
    let _alone = alone(file).map_err(unusable)?;
    let mut groups = read(file).map_err(unusable)?;
    let mut removed = false;
    for one in (groups.iter_mut()).filter(|one| group.is_none_or(|wanted| one.id == wanted)) {
        let before = one.peers.len();
        one.peers.retain(|peer| peer.id != id);
        removed |= one.peers.len() != before;
    }
    if removed {
        save(file, &groups).map_err(unusable)?;
    }
    Ok(removed)
}

fn group_name(name: &str) -> Result<String, AddError> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > MAX_PEER_NAME || name.chars().any(char::is_control)
    {
        return Err(AddError::BadName);
    }
    Ok(name.to_string())
}

/// A new group, on and with no PC: its id.
pub fn create_group(file: &Path, name: &str) -> Result<u64, AddError> {
    let name = group_name(name)?;
    let _alone = alone(file).map_err(unusable)?;
    let mut groups = read(file).map_err(unusable)?;
    if groups.len() >= MAX_GROUPS {
        return Err(AddError::ManyGroups);
    }
    let last = groups.iter().map(|group| group.id).max().unwrap_or(0);
    let id = last.saturating_add(1);
    groups.push(OwnGroup {
        id,
        name,
        on: true,
        peers: Vec::new(),
    });
    save(file, &groups).map_err(unusable)?;
    Ok(id)
}

/// Renames the group `id`, or turns it on or off.
pub fn change_group(
    file: &Path,
    id: u64,
    name: Option<&str>,
    on: Option<bool>,
) -> Result<(), AddError> {
    let name = name.map(group_name).transpose()?;
    let _alone = alone(file).map_err(unusable)?;
    let mut groups = read(file).map_err(unusable)?;
    let group = groups.iter_mut().find(|group| group.id == id);
    let group = group.ok_or(AddError::NoGroup)?;
    if let Some(name) = name {
        group.name = name;
    }
    if let Some(on) = on {
        group.on = on;
    }
    save(file, &groups).map_err(unusable)
}

/// Removes the group `id` and its invitation; `false`: there was none.
pub fn remove_group(file: &Path, id: u64) -> Result<bool, AddError> {
    let _alone = alone(file).map_err(unusable)?;
    let mut groups = read(file).map_err(unusable)?;
    let before = groups.len();
    groups.retain(|group| group.id != id);
    if groups.len() == before {
        return Ok(false);
    }
    // A later group may take its id.
    let mut invites = read_invites(file);
    if invites.iter().any(|invite| invite.group == id) {
        invites.retain(|invite| invite.group != id);
        save_invites(file, &invites).map_err(unusable)?;
    }
    save(file, &groups).map_err(unusable)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_list_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let file = file(&dir.path().join("identity.key"));
        assert!(ids_of_all_groups(&file).is_empty());
        std::fs::write(&file, "[{").unwrap();
        assert!(ids_of_all_groups(&file).is_empty());
        assert!(ids_of_groups_on(&file).is_empty());
        let (me, other) = (PeerId::random(), PeerId::random().to_string());
        // What it held is not lost to a new one.
        let added = add(&file, None, &other, "desk", me);
        assert!(matches!(added, Err(AddError::File(_))), "{added:?}");
        assert!(matches!(create_group(&file, "new"), Err(AddError::File(_))));
        assert!(matches!(invite(&file, None, me), Err(AddError::File(_))));
        assert!(remove(&file, None, &other).is_err());
        assert!(remove_group(&file, 1).is_err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "[{");
    }

    #[test]
    fn a_list_without_groups_is_read_as_one_that_is_on() {
        let dir = tempfile::tempdir().unwrap();
        let file = file(&dir.path().join("identity.key"));
        let (me, one, two) = (PeerId::random(), PeerId::random(), PeerId::random());
        add(&file, None, &one.to_string(), "one", me).unwrap();
        assert_eq!(ids_of_groups_on(&file), BTreeSet::from([one]));
        // As an earlier version wrote it, or another process.
        let other = serde_json::json!([{ "id": two.to_string(), "name": "two", "added": 1 }]);
        std::fs::write(&file, other.to_string()).unwrap();
        assert_eq!(ids_of_groups_on(&file), BTreeSet::from([two]));
        let groups = read(&file).unwrap();
        assert_eq!(
            (groups[0].id, groups[0].name.as_str(), groups[0].on),
            (1, "", true)
        );
        // Written in the new form at the first change.
        create_group(&file, "work").unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.starts_with(r#"{"groups":"#), "{text}");
        assert_eq!(read(&file).unwrap().len(), 2);
    }

    #[test]
    fn a_group_that_is_off_may_ask_but_gets_no_questions() {
        let dir = tempfile::tempdir().unwrap();
        let file = file(&dir.path().join("identity.key"));
        let (me, one, two) = (PeerId::random(), PeerId::random(), PeerId::random());
        let home = create_group(&file, " home ").unwrap();
        let work = create_group(&file, "work").unwrap();
        add(&file, Some(home), &one.to_string(), "desk", me).unwrap();
        add(&file, Some(work), &two.to_string(), "", me).unwrap();
        change_group(&file, work, None, Some(false)).unwrap();
        assert_eq!(ids_of_all_groups(&file), BTreeSet::from([one, two]));
        assert_eq!(ids_of_groups_on(&file), BTreeSet::from([one]));
        // In a group that is on too, it gets them; and it keeps one name.
        add(&file, Some(work), &one.to_string(), "", me).unwrap();
        change_group(&file, home, Some("house"), Some(false)).unwrap();
        change_group(&file, work, None, Some(true)).unwrap();
        assert_eq!(ids_of_groups_on(&file), BTreeSet::from([one, two]));
        let groups = read(&file).unwrap();
        assert_eq!(groups[0].name, "house");
        assert_eq!(groups[1].peers[1].name, "desk");
        assert_eq!(distinct(&groups).len(), 2);
        assert!(remove(&file, Some(work), &one.to_string()).unwrap());
        assert_eq!(ids_of_all_groups(&file), BTreeSet::from([one, two]));
        assert!(remove_group(&file, home).unwrap());
        assert!(!remove_group(&file, home).unwrap());
        assert_eq!(ids_of_all_groups(&file), BTreeSet::from([two]));
        let gone = add(&file, Some(home), &one.to_string(), "", me);
        assert_eq!(gone, Err(AddError::NoGroup));
        assert_eq!(
            change_group(&file, home, None, Some(true)),
            Err(AddError::NoGroup)
        );
    }

    #[test]
    fn a_group_needs_a_name_and_only_so_many_fit() {
        let dir = tempfile::tempdir().unwrap();
        let file = file(&dir.path().join("identity.key"));
        let long = "x".repeat(MAX_PEER_NAME + 1);
        for name in ["", "  ", "a\nb", long.as_str()] {
            assert_eq!(
                create_group(&file, name),
                Err(AddError::BadName),
                "{name:?}"
            );
        }
        for at in 0..MAX_GROUPS {
            create_group(&file, &at.to_string()).unwrap();
        }
        assert_eq!(create_group(&file, "more"), Err(AddError::ManyGroups));
        assert_eq!(
            change_group(&file, 1, Some(""), None),
            Err(AddError::BadName)
        );
    }

    #[test]
    fn an_invitation_adds_one_pc_once_and_in_time() {
        let dir = tempfile::tempdir().unwrap();
        let file = file(&dir.path().join("identity.key"));
        let (me, one, two) = (PeerId::random(), PeerId::random(), PeerId::random());
        assert!(!accept(&file, "", one, me), "nobody was invited");
        let code = invite(&file, None, me).unwrap();
        let (id, secret) = split_code(&code);
        assert_eq!(id, me.to_string());
        let secret = secret.unwrap();
        let kept = std::fs::read_to_string(invite_file(&file)).unwrap();
        assert!(!kept.contains(secret), "{kept}");
        // A wrong one does not use it up.
        assert!(!accept(&file, "wrong", two, me));
        assert!(accept(&file, secret, one, me));
        assert!(!accept(&file, secret, two, me), "it serves once");
        assert_eq!(ids_of_all_groups(&file), BTreeSet::from([one]));
        // Its answer was lost and it asks again; but not once it was taken off.
        assert!(accept(&file, secret, one, me));
        assert!(remove(&file, None, &one.to_string()).unwrap());
        assert!(!accept(&file, secret, one, me));
        add(&file, None, &one.to_string(), "", me).unwrap();
        rename(&file, &one.to_string(), " desk ").unwrap();
        assert_eq!(read(&file).unwrap()[0].peers[0].name, "desk");
        // One already listed may join again.
        let again = invite(&file, None, me).unwrap();
        assert!(accept(&file, split_code(&again).1.unwrap(), one, me));
        // Past its time, and with a time too far away.
        for until in [crate::unix_now(), crate::unix_now() + 10 * INVITE_SECS] {
            let hash = hash("late");
            let late = Invite {
                hash,
                until,
                used_by: None,
                group: 1,
            };
            save_invites(&file, &[late]).unwrap();
            assert!(!accept(&file, "late", two, me), "{until}");
        }
        assert_eq!(split_code(" 12D3a "), ("12D3a", None));
    }

    #[test]
    fn an_invitation_is_to_its_group_alone() {
        let dir = tempfile::tempdir().unwrap();
        let file = file(&dir.path().join("identity.key"));
        let (me, one) = (PeerId::random(), PeerId::random());
        create_group(&file, "home").unwrap();
        let work = create_group(&file, "work").unwrap();
        let code = invite(&file, Some(work), me).unwrap();
        let secret = split_code(&code).1.unwrap();
        assert!(accept(&file, secret, one, me));
        let groups = read(&file).unwrap();
        assert!(groups[0].peers.is_empty());
        assert_eq!(groups[1].peers[0].id, one.to_string());
        // Gone with its group, even if another takes its id.
        let code = invite(&file, Some(work), me).unwrap();
        assert!(remove_group(&file, work).unwrap());
        assert_eq!(create_group(&file, "new"), Ok(work));
        assert!(!accept(&file, split_code(&code).1.unwrap(), one, me));
        assert_eq!(invite(&file, Some(99), me), Err(AddError::NoGroup));
    }

    #[test]
    fn an_invitation_ends_the_one_before_to_its_group_alone() {
        let dir = tempfile::tempdir().unwrap();
        let file = file(&dir.path().join("identity.key"));
        let (me, one, two) = (PeerId::random(), PeerId::random(), PeerId::random());
        let home = create_group(&file, "home").unwrap();
        let work = create_group(&file, "work").unwrap();
        let old = invite(&file, Some(home), me).unwrap();
        let to_home = invite(&file, Some(home), me).unwrap();
        let to_work = invite(&file, Some(work), me).unwrap();
        let brings = |code: &str, peer| accept(&file, split_code(code).1.unwrap(), peer, me);
        assert!(!brings(&old, one));
        assert!(brings(&to_home, one));
        assert!(brings(&to_work, two));
        // Each was used up on its own.
        assert!(!brings(&to_home, two));
        assert!(!brings(&to_work, one));
        let groups = read(&file).unwrap();
        assert_eq!(groups[0].peers[0].id, one.to_string());
        assert_eq!(groups[1].peers[0].id, two.to_string());
    }

    #[test]
    fn only_another_pc_is_added_once() {
        let dir = tempfile::tempdir().unwrap();
        let file = file(&dir.path().join("identity.key"));
        let (me, one) = (PeerId::random(), PeerId::random().to_string());
        assert_eq!(add(&file, None, "nonsense", "", me), Err(AddError::BadId));
        let own = add(&file, None, &me.to_string(), "", me);
        assert_eq!(own, Err(AddError::Own));
        add(&file, None, &one, "", me).unwrap();
        let twice = add(&file, None, &one, "again", me);
        assert_eq!(twice, Err(AddError::Duplicate));
        for _ in 1..MAX_OWN_PEERS {
            add(&file, None, &PeerId::random().to_string(), "", me).unwrap();
        }
        let other = create_group(&file, "other").unwrap();
        let one_more = add(&file, Some(other), &PeerId::random().to_string(), "", me);
        assert_eq!(one_more, Err(AddError::Full));
        // An invitation with no room for its PC is not used up.
        let code = invite(&file, Some(other), me).unwrap();
        let secret = split_code(&code).1.unwrap();
        assert!(is_secret(secret) && !is_secret("guess"));
        let late = PeerId::random();
        assert!(!accept(&file, secret, late, me));
        // One listed already takes no more room.
        add(&file, Some(other), &one, "", me).unwrap();
        assert!(remove(&file, None, &one).unwrap());
        assert!(!remove(&file, None, &one).unwrap());
        assert!(accept(&file, secret, late, me));
    }
}
