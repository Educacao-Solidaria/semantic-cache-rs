//! Políticas de despejo em memória para controle de capacidade do cache.

pub mod lfu;
pub mod lru;

pub use lfu::{LfuPolicy, LfuStore};
pub use lru::{LruPolicy, LruStore};

/// Contrato comum para políticas de seleção de vítimas em memória (LRU, LFU, etc.).
pub trait EvictionPolicy: Send + Sync {
    /// Registra acesso a uma chave existente e retorna `true` se ela estava rastreada.
    fn record_access(&mut self, key: &str) -> bool;

    /// Registra inserção ou atualização de `key`, retornando a vítima despejada caso
    /// a capacidade máxima tenha sido atingida.
    fn record_insert(&mut self, key: String) -> Option<String>;

    /// Remove explicitamente uma chave rastreada pela política.
    fn remove(&mut self, key: &str) -> bool;

    /// Seleciona e remove a próxima vítima de despejo conforme a política.
    fn pop_victim(&mut self) -> Option<String>;

    /// Consulta a próxima candidata a despejo sem removê-la.
    fn peek_victim(&self) -> Option<&str>;

    /// Quantidade atual de chaves rastreadas pela política.
    fn len(&self) -> usize;

    /// Indica se nenhuma chave está rastreada.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Descarta todas as chaves rastreadas.
    fn clear(&mut self);
}
