import Base
import ./Search.bend as S

law cache_valid:
  for -T: Type
  for -source: S.Expr<T>
  for cache: S.Cache<T, source>
  {S.read(T, source, cache) == S.serial(T, source) : T}

law complete_backup:
  for -T: Type
  for -after: S.Expr<T>
  for wave: S.Wave<T, after>
  {S.read(T, after, S.repair(T, after, wave)) == S.serial(T, after) : T}
