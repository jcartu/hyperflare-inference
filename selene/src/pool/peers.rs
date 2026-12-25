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

    fn agreement(&self, records: &[Vec<u8>]) -> Result<Option<Vec<[u8; 16]>>> {
        if self.enabled && (u32::try_from(self.rank).is_err() || u32::try_from(self.world).is_err())
        {
            return Err(invalid("pool rank or world exceeds wire limit"));
        }
        if records.len() != self.world || records.get(self.rank) != Some(&self.encode()) {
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

struct PoolListeners {
    v4: Option<(TcpListener, u16)>,
    v6: Option<(TcpListener, u16)>,
    first_v6: bool,
}

impl PoolListeners {
    fn bind(addresses: &[(SocketAddr, SocketAddr)]) -> Result<Self> {
        let Some((_, first_local)) = addresses.first() else {
            return Err(invalid("a multi-host pool needs a peer rank"));
        };
        let first_v6 = first_local.ip().to_canonical().is_ipv6();
        let mut needs_v4 = false;
        let mut needs_v6 = false;
        for (_, local) in addresses {
            match local.ip().to_canonical() {
                IpAddr::V4(_) => needs_v4 = true,
                IpAddr::V6(_) => needs_v6 = true,
            }
        }
        let v4 = if needs_v4 {
            let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0))
                .map_err(|e| record::io_failure("listen for pool ranks", e))?;
            let port = listener
                .local_addr()
                .map_err(|e| record::io_failure("inspect pool listener", e))?
                .port();
            Some((listener, port))
        } else {
            None
        };
        let v6 = if needs_v6 {
            let listener = TcpListener::bind(SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0))
                .map_err(|e| record::io_failure("listen for pool ranks", e))?;
            let port = listener
                .local_addr()
                .map_err(|e| record::io_failure("inspect pool listener", e))?
                .port();
            Some((listener, port))
        } else {
            None
        };
        Ok(Self { v4, v6, first_v6 })
    }

    fn advertised_address(&self, local: SocketAddr) -> Result<SocketAddr> {
        let ip = local.ip().to_canonical();
        let port = match ip {
            IpAddr::V4(_) => self
                .v4
                .as_ref()
                .map(|(_, port)| *port)
                .ok_or_else(|| invalid("missing IPv4 pool listener"))?,
            IpAddr::V6(_) => self
                .v6
                .as_ref()
                .map(|(_, port)| *port)
                .ok_or_else(|| invalid("missing IPv6 pool listener"))?,
        };
        Ok(SocketAddr::new(ip, port))
    }

    fn set_nonblocking(&self) -> Result<()> {
        for listener in self.listeners() {
            listener
                .set_nonblocking(true)
                .map_err(|e| record::io_failure("configure pool listener", e))?;
        }
        Ok(())
    }

    fn listeners(&self) -> impl Iterator<Item = &TcpListener> {
        self.v4
            .as_ref()
            .map(|(listener, _)| listener)
            .into_iter()
            .chain(self.v6.as_ref().map(|(listener, _)| listener))
    }

    fn into_primary(self) -> Option<TcpListener> {
        let primary = if self.first_v6 {
            self.v6.or(self.v4)
        } else {
            self.v4.or(self.v6)
        };
        primary.map(|(listener, _)| listener)
    }
}

/// Rank zero's pool-only rendezvous, before registration and cache sizing.
pub fn pool_rank_zero(
    offer: PoolOffer,
    records: &[Vec<u8>],
    addresses: &[(SocketAddr, SocketAddr)],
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
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    while links.iter().any(Option::is_none) {
        if Instant::now() >= deadline {
            return Err(invalid("peer ranks did not connect their pool links"));
        }
        let mut accepted_any = false;
        for listener in listeners.listeners() {
            let (stream, address) = match listener.accept() {
                Ok(pair) => {
                    accepted_any = true;
                    pair
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                Err(e) => return Err(record::io_failure("accept a pool rank", e)),
            };
            let mut link = Link::new(stream)?;
            let Ok(hello) = link.expect(HELLO, HANDSHAKE_TIMEOUT) else {
                continue;
            };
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
            links[rank - 1] = Some(link);
            if !links.iter().any(Option::is_none) {
                break;
            }
        }
        if !accepted_any {
            std::thread::sleep(IDLE);
        }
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
