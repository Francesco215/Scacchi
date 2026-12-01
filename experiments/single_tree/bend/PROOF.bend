import Base
import ./Search.bend as S
import ./LAWS.bend as Laws

def Laws.cache_valid(T, source, cache):
  match cache:
    case S.Saved{value, valid}: valid

def Laws.complete_backup(T, after, wave):
  Laws.cache_valid(T, after, S.repair(T, after, wave))
