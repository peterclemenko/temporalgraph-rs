//! Minimal `prost` message definitions for Dgraph's `api.Dgraph` gRPC service.
//!
//! Defining these messages directly via `prost::Message` avoids requiring a build-time
//! `protoc` binary while speaking the standard Dgraph v21+/v24+ gRPC wire protocol.

use std::collections::HashMap;
use std::marker::PhantomData;

use prost::Message;
use tonic::Status;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};

/// Minimal `tonic::codec::Codec` implementation for `prost::Message` types.
#[derive(Debug, Clone)]
pub struct ProstCodec<T, U>(PhantomData<(T, U)>);

impl<T, U> Default for ProstCodec<T, U> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

#[derive(Debug, Clone)]
pub struct ProstEncoder<T>(PhantomData<T>);

impl<T: Message> Encoder for ProstEncoder<T> {
    type Item = T;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        item.encode(dst)
            .map_err(|e| Status::internal(format!("prost encode error: {e}")))
    }
}

#[derive(Debug, Clone)]
pub struct ProstDecoder<U>(PhantomData<U>);

impl<U: Message + Default> Decoder for ProstDecoder<U> {
    type Item = U;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        let item =
            U::decode(src).map_err(|e| Status::internal(format!("prost decode error: {e}")))?;
        Ok(Some(item))
    }
}

impl<T, U> Codec for ProstCodec<T, U>
where
    T: Message + Send + 'static,
    U: Message + Default + Send + 'static,
{
    type Encode = T;
    type Decode = U;
    type Encoder = ProstEncoder<T>;
    type Decoder = ProstDecoder<U>;

    fn encoder(&mut self) -> Self::Encoder {
        ProstEncoder(PhantomData)
    }

    fn decoder(&mut self) -> Self::Decoder {
        ProstDecoder(PhantomData)
    }
}

/// Dgraph `api.Operation` (schema / drop / alter).
#[derive(Clone, PartialEq, Message)]
pub struct Operation {
    #[prost(string, tag = "1")]
    pub schema: String,
    #[prost(string, tag = "2")]
    pub drop_attr: String,
    #[prost(bool, tag = "3")]
    pub drop_all: bool,
    #[prost(bool, tag = "5")]
    pub run_in_background: bool,
}

/// Dgraph `api.Payload` (returned by `Alter` / `CheckVersion`).
#[derive(Clone, PartialEq, Message)]
pub struct Payload {
    #[prost(bytes = "vec", tag = "1")]
    pub data: Vec<u8>,
}

/// Dgraph `api.Request` (query + optional mutations).
#[derive(Clone, PartialEq, Message)]
pub struct Request {
    #[prost(uint64, tag = "1")]
    pub start_ts: u64,
    #[prost(string, tag = "4")]
    pub query: String,
    #[prost(map = "string, string", tag = "5")]
    pub vars: HashMap<String, String>,
    #[prost(bool, tag = "6")]
    pub read_only: bool,
    #[prost(bool, tag = "7")]
    pub best_effort: bool,
    #[prost(message, repeated, tag = "12")]
    pub mutations: Vec<Mutation>,
    #[prost(bool, tag = "13")]
    pub commit_now: bool,
}

/// Dgraph `api.Mutation`.
#[derive(Clone, PartialEq, Message)]
pub struct Mutation {
    #[prost(bytes = "vec", tag = "1")]
    pub set_json: Vec<u8>,
    #[prost(bytes = "vec", tag = "2")]
    pub delete_json: Vec<u8>,
    #[prost(bytes = "vec", tag = "3")]
    pub set_nquads: Vec<u8>,
    #[prost(bytes = "vec", tag = "4")]
    pub del_nquads: Vec<u8>,
    #[prost(string, tag = "9")]
    pub cond: String,
    #[prost(bool, tag = "14")]
    pub commit_now: bool,
}

/// Dgraph `api.Response`.
#[derive(Clone, PartialEq, Message)]
pub struct Response {
    #[prost(bytes = "vec", tag = "1")]
    pub json: Vec<u8>,
    #[prost(message, optional, tag = "2")]
    pub txn: Option<TxnContext>,
}

/// Dgraph `api.TxnContext`.
#[derive(Clone, PartialEq, Message)]
pub struct TxnContext {
    #[prost(uint64, tag = "1")]
    pub start_ts: u64,
    #[prost(uint64, tag = "2")]
    pub commit_ts: u64,
    #[prost(bool, tag = "3")]
    pub aborted: bool,
    #[prost(string, repeated, tag = "4")]
    pub keys: Vec<String>,
    #[prost(string, repeated, tag = "5")]
    pub preds: Vec<String>,
}

/// Dgraph `api.Check`.
#[derive(Clone, PartialEq, Message)]
pub struct Check {}

/// Dgraph `api.Version`.
#[derive(Clone, PartialEq, Message)]
pub struct Version {
    #[prost(string, tag = "1")]
    pub tag: String,
}
