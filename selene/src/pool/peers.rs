/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{
    Result,
    geometry::invalid,
    record,
    shard::{IDLE, Link, Reader, Writer, nonce},
};
use std::{
    io::ErrorKind,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream},
    time::{Duration, Instant},
};
const HELLO: u8 = 1;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(60);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

const POOL: u8 = 11;

/// Pool agreement before any rank sizes its cache. Disk agreement happens later.
#[derive(Clone)]
pub struct PoolOffer {
    pub enabled: bool,
    pub identity: [u8; 32],
    pub layout: [u8; 16],
    pub codec_profile: Option<[u8; 32]>,
    pub rank: usize,
    pub world: usize,
    pub gpu_uuid: [u8; 16],
}

/// Dedicated pool connections, in rank order, and the whole instance's GPU identity.
pub struct PoolPeers {
    pub links: Vec<Link>,
    pub gpu_uuids: Vec<[u8; 16]>,
    pub rank: usize,
    pub listener: Option<(TcpListener, [u8; 16])>,
}

impl PoolOffer {
    pub fn encode(&self) -> Vec<u8> {
        let mut writer = Writer::new(POOL);
        writer.u8(self.enabled as u8);
        if self.enabled {
            writer
                .bytes(&self.identity)
                .bytes(&self.layout)
                .u32(self.rank as u32)
                .u32(self.world as u32)
                .bytes(&self.gpu_uuid);
            if let Some(profile) = &self.codec_profile {
                writer.u8(1).bytes(profile);
            }
        }
        writer.finish()[5..].to_vec()
    }

    /// Encode this offer after verifying that enabled rank and world values fit in the `u32`
    /// wire representation.
    pub fn encode_checked(&self) -> Result<Vec<u8>> {
        if self.enabled && (u32::try_from(self.rank).is_err() || u32::try_from(self.world).is_err())
        {
            return Err(invalid("pool rank or world exceeds wire limit"));
        }
        Ok(self.encode())
    }

    fn agreement(&self, records: &[Vec<u8>]) -> Result<Option<Vec<[u8; 16]>>> {
        let expected = self.encode_checked()?;
        if records.len() != self.world || records.get(self.rank) != Some(&expected) {
            return Err(invalid("pool rendezvous describes a different world"));
        }
        let mut uuids = Vec::new();
        for (rank, record) in records.iter().enumerate() {
            let mut reader = Reader(record);
            let enabled = reader.u8()?;
            if enabled > 1 || (enabled == 1) != self.enabled {
                return Err(invalid(format!(
                    "rank {rank} selected different prefix pool settings; configure a pool on every rank or none"
                )));
            }
            if enabled == 1 {
                if reader.take(32)? != self.identity
                    || reader.take(16)? != self.layout
                    || reader.u32()? as usize != rank
                    || reader.u32()? as usize != self.world
                {
                    return Err(invalid(format!(
                        "rank {rank} describes a different pool identity, cache layout or rank binding"
                    )));
                }
                uuids.push(reader.take(16)?.try_into().unwrap());
                let profile = if reader.0.is_empty() {
                    None
                } else {
                    let has_codec = reader.u8()?;
                    if has_codec != 1 {
                        return Err(invalid(format!(
                            "rank {rank} sent an invalid codec profile flag"
                        )));
                    }
                    Some(<[u8; 32]>::try_from(reader.take(32)?).unwrap())
                };
                if profile != self.codec_profile {
                    return Err(invalid(format!(
                        "rank {rank} selected different lossless KV compression settings; configure the same mode on every rank"
                    )));
                }
            }
            reader.end()?;
        }
        Ok(self.enabled.then_some(uuids))
    }
}

fn peer_ip_matches(accepted: IpAddr, expected: IpAddr) -> bool {
    accepted.to_canonical() == expected.to_canonical()
}

/// Bind a single wildcard IPv6 socket with `IPV6_V6ONLY = 0` so both IPv4 (including IPv4-mapped
/// IPv6) and native IPv6 peers remain reachable on one listener through both pool and disk startup.
#[cfg(unix)]
fn bind_dual_stack_listener() -> std::io::Result<TcpListener> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
        target_os = "solaris",
        target_os = "illumos",
    ))]
    let sock_type = libc::SOCK_STREAM | libc::SOCK_CLOEXEC;
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
        target_os = "solaris",
        target_os = "illumos",
    )))]
    let sock_type = libc::SOCK_STREAM;

    // SAFETY: Creates a new IPv6 stream socket descriptor; checked for `< 0` before wrapping.
    let fd = unsafe { libc::socket(libc::AF_INET6, sock_type, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a freshly created valid socket descriptor owned exclusively here.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
        target_os = "solaris",
        target_os = "illumos",
    )))]
    // SAFETY: `owned` is a valid open socket descriptor.
    if unsafe { libc::fcntl(owned.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let v6only: libc::c_int = 0;
    // SAFETY: `v6only` is a valid `c_int` matching `IPV6_V6ONLY`'s expected option length.
    if unsafe {
        libc::setsockopt(
            owned.as_raw_fd(),
            libc::IPPROTO_IPV6,
            libc::IPV6_V6ONLY,
            (&v6only as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `sockaddr_in6` is a plain C struct; zero-initialization represents `[::]:0`.
    let mut addr: libc::sockaddr_in6 = unsafe { std::mem::zeroed() };
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    {
        addr.sin6_len = std::mem::size_of::<libc::sockaddr_in6>() as u8;
    }
    addr.sin6_family = libc::AF_INET6 as libc::sa_family_t;
    addr.sin6_port = 0;
    addr.sin6_addr = libc::in6_addr { s6_addr: [0; 16] };
    // SAFETY: `addr` is properly initialized with exact length `size_of::<sockaddr_in6>()`.
    if unsafe {
        libc::bind(
            owned.as_raw_fd(),
            (&addr as *const libc::sockaddr_in6).cast(),
            std::mem::size_of::<libc::sockaddr_in6>() as libc::socklen_t,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `owned` is a bound stream socket.
    if unsafe { libc::listen(owned.as_raw_fd(), 128) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(TcpListener::from(owned))
}

#[cfg(not(unix))]
fn bind_dual_stack_listener() -> std::io::Result<TcpListener> {
    Err(std::io::Error::from(ErrorKind::Unsupported))
}

struct PoolListeners {
    listener: TcpListener,
    port: u16,
}

impl PoolListeners {
    fn bind(addresses: &[(SocketAddr, SocketAddr)]) -> Result<Self> {
        if addresses.is_empty() {
            return Err(invalid("a multi-host pool needs a peer rank"));
        }
        let mut needs_v4 = false;
        let mut needs_v6 = false;
        for (_, local) in addresses {
            match local.ip().to_canonical() {
                IpAddr::V4(_) => needs_v4 = true,
                IpAddr::V6(_) => needs_v6 = true,
            }
        }
        let listener = if needs_v4 && needs_v6 {
            bind_dual_stack_listener()
                .map_err(|e| record::io_failure("listen for mixed-family pool ranks", e))?
        } else {
            let wildcard = if needs_v6 {
                SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0)
            } else {
                SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0)
            };
            TcpListener::bind(wildcard)
                .map_err(|e| record::io_failure("listen for pool ranks", e))?
        };
        let port = listener
            .local_addr()
            .map_err(|e| record::io_failure("inspect pool listener", e))?
            .port();
        Ok(Self { listener, port })
    }

    fn advertised_address(&self, local: SocketAddr) -> Result<SocketAddr> {
        Ok(SocketAddr::new(local.ip().to_canonical(), self.port))
    }

    fn set_nonblocking(&self) -> Result<()> {
        self.listener
            .set_nonblocking(true)
            .map_err(|e| record::io_failure("configure pool listener", e))
    }

    fn accept(&self) -> std::io::Result<(TcpStream, SocketAddr)> {
        self.listener.accept()
    }

    fn into_primary(self) -> Option<TcpListener> {
        Some(self.listener)
    }
}

/// Rank zero's pool-only rendezvous, before registration and cache sizing.
pub fn pool_rank_zero(
    offer: PoolOffer,
    records: &[Vec<u8>],
    addresses: &[(SocketAddr, SocketAddr)],
    send: impl FnOnce(Vec<Vec<u8>>) -> Result<()>,
) -> Result<Option<PoolPeers>> {
    pool_rank_zero_with_timeouts(
        offer,
        records,
        addresses,
        CONNECT_TIMEOUT,
        HANDSHAKE_TIMEOUT,
        send,
    )
}

fn pool_rank_zero_with_timeouts(
    offer: PoolOffer,
    records: &[Vec<u8>],
    addresses: &[(SocketAddr, SocketAddr)],
    connect_timeout: Duration,
    handshake_timeout: Duration,
    send: impl FnOnce(Vec<Vec<u8>>) -> Result<()>,
) -> Result<Option<PoolPeers>> {
    if offer.rank != 0 {
        return Err(invalid("pool rank zero rendezvous requires rank 0"));
    }
    let Some(gpu_uuids) = offer.agreement(records)? else {
        return Ok(None);
    };
    if !addresses.is_empty() && addresses.len() + 1 != offer.world {
        return Err(invalid(format!(
            "pool peer address count ({}) disagrees with world size ({})",
            addresses.len(),
            offer.world
        )));
    }
    let listeners = PoolListeners::bind(addresses)?;
    let token = nonce()?;
    let mut offers = vec![Vec::new()];
    for (_, local) in addresses {
        let mut writer = Writer::new(POOL);
        writer
            .bytes(&token)
            .text(&listeners.advertised_address(*local)?.to_string());
        offers.push(writer.finish()[5..].to_vec());
    }
    send(offers)?;
    listeners.set_nonblocking()?;
    let mut links: Vec<Option<Link>> = (1..offer.world).map(|_| None).collect();
    let deadline = Instant::now() + connect_timeout;
    while links.iter().any(Option::is_none) {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(invalid("peer ranks did not connect their pool links"));
        }
        let (stream, address) = match listeners.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(invalid("peer ranks did not connect their pool links"));
                }
                std::thread::sleep(IDLE.min(remaining));
                continue;
            }
            Err(e) => return Err(record::io_failure("accept a pool rank", e)),
        };
        let Ok(mut link) = Link::new(stream) else {
            continue;
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(invalid("peer ranks did not connect their pool links"));
        }
        let wait = handshake_timeout.min(remaining);
        let Ok(hello) = link.expect(HELLO, wait) else {
            continue;
        };
        if Instant::now() >= deadline {
            return Err(invalid("peer ranks did not connect their pool links"));
        }
        let mut reader = Reader(&hello);
        let (Ok(offered), Ok(rank)) = (reader.take(16), reader.u32()) else {
            continue;
        };
        let rank = rank as usize;
        if offered != token
            || !(1..offer.world).contains(&rank)
            || links[rank - 1].is_some()
            || !peer_ip_matches(address.ip(), addresses[rank - 1].0.ip())
            || reader.end().is_err()
        {
            continue;
        }
        if Instant::now() >= deadline {
            return Err(invalid("peer ranks did not connect their pool links"));
        }
        links[rank - 1] = Some(link);
    }
    Ok(Some(PoolPeers {
        links: links.into_iter().map(Option::unwrap).collect(),
        gpu_uuids,
        rank: 0,
        listener: listeners.into_primary().map(|listener| (listener, token)),
    }))
}

/// A peer's matching pool rendezvous. Selene exchanges session secrets and attachment bindings
/// over this link, using the agreed whole-instance identity.
pub fn pool_peer(
    offer: PoolOffer,
    records: &[Vec<u8>],
    receive: impl FnOnce() -> Result<Vec<Vec<u8>>>,
) -> Result<Option<PoolPeers>> {
    if offer.rank == 0 {
        return Err(invalid("pool peer rendezvous requires a non-zero rank"));
    }
    let rank_u32 =
        u32::try_from(offer.rank).map_err(|_| invalid("pool peer rank exceeds wire limit"))?;
    let Some(gpu_uuids) = offer.agreement(records)? else {
        return Ok(None);
    };
    let records = receive()?;
    let first = records
        .first()
        .ok_or_else(|| invalid("empty pool rank rendezvous response"))?;
    let mut reader = Reader(first);
    let token = reader.take(16)?;
    let address: SocketAddr = reader
        .text()?
        .parse()
        .map_err(|_| invalid("malformed pool rank address"))?;
    reader.end()?;
    let connected = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT)
        .map_err(|e| record::io_failure("connect a pool rank", e))?;
    let mut link = Link::new(connected)?;
    let mut hello = Writer::new(HELLO);
    hello.bytes(token).u32(rank_u32);
    link.send(&hello.finish())?;
    Ok(Some(PoolPeers {
        links: vec![link],
        gpu_uuids,
        rank: offer.rank,
        listener: None,
    }))
}

#[cfg(test)]
mod tests;
