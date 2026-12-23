use crate::error::{last_error, Error, Result};
use arcflare_sys::*;
use std::ffi::CString;
use std::ops::{BitAnd, BitOr, Not};

#[derive(Debug, Clone, PartialEq)]
pub enum FilterValue {
    Int(i64),
    Float(f64),
    Str(String),
}

impl From<i64> for FilterValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<i32> for FilterValue {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<f64> for FilterValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<f32> for FilterValue {
    fn from(v: f32) -> Self {
        Self::Float(f64::from(v))
    }
}

impl From<&str> for FilterValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_owned())
    }
}

impl From<String> for FilterValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}

#[derive(Debug, Clone)]
pub enum Filter {
    Eq {
        field: String,
        val: FilterValue,
    },
    Ne {
        field: String,
        val: FilterValue,
    },
    Lt {
        field: String,
        val: FilterValue,
    },
    Le {
        field: String,
        val: FilterValue,
    },
    Gt {
        field: String,
        val: FilterValue,
    },
    Ge {
        field: String,
        val: FilterValue,
    },
    Between {
        field: String,
        lo: FilterValue,
        hi: FilterValue,
    },
    In {
        field: String,
        vals: Vec<FilterValue>,
    },
    And(Box<Filter>, Box<Filter>),
    Or(Box<Filter>, Box<Filter>),
    Not(Box<Filter>),
}

impl Filter {
    #[must_use]
    pub fn eq(field: impl Into<String>, val: impl Into<FilterValue>) -> Self {
        Self::Eq {
            field: field.into(),
            val: val.into(),
        }
    }

    #[must_use]
    pub fn ne(field: impl Into<String>, val: impl Into<FilterValue>) -> Self {
        Self::Ne {
            field: field.into(),
            val: val.into(),
        }
    }

    #[must_use]
    pub fn lt(field: impl Into<String>, val: impl Into<FilterValue>) -> Self {
        Self::Lt {
            field: field.into(),
            val: val.into(),
        }
    }

    #[must_use]
    pub fn le(field: impl Into<String>, val: impl Into<FilterValue>) -> Self {
        Self::Le {
            field: field.into(),
            val: val.into(),
        }
    }

    #[must_use]
    pub fn gt(field: impl Into<String>, val: impl Into<FilterValue>) -> Self {
        Self::Gt {
            field: field.into(),
            val: val.into(),
        }
    }

    #[must_use]
    pub fn ge(field: impl Into<String>, val: impl Into<FilterValue>) -> Self {
        Self::Ge {
            field: field.into(),
            val: val.into(),
        }
    }

    #[must_use]
    pub fn between(
        field: impl Into<String>,
        lo: impl Into<FilterValue>,
        hi: impl Into<FilterValue>,
    ) -> Self {
        Self::Between {
            field: field.into(),
            lo: lo.into(),
            hi: hi.into(),
        }
    }

    #[must_use]
    pub fn in_values<I, V>(field: impl Into<String>, vals: I) -> Self
    where
        I: IntoIterator<Item = V>,
        V: Into<FilterValue>,
    {
        Self::In {
            field: field.into(),
            vals: vals.into_iter().map(Into::into).collect(),
        }
    }

    #[must_use]
    pub fn and(self, other: Self) -> Self {
        Self::And(Box::new(self), Box::new(other))
    }

    #[must_use]
    pub fn or(self, other: Self) -> Self {
        Self::Or(Box::new(self), Box::new(other))
    }

    #[must_use]
    pub fn negate(self) -> Self {
        Self::Not(Box::new(self))
    }
}

impl BitAnd for Filter {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        self.and(rhs)
    }
}

impl BitOr for Filter {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        self.or(rhs)
    }
}

impl Not for Filter {
    type Output = Self;
    fn not(self) -> Self {
        self.negate()
    }
}

pub(crate) struct OwnedCFilter {
    ptr: *mut ArcFlare_Filter,
}

impl OwnedCFilter {
    pub(crate) fn as_ptr(&self) -> *const ArcFlare_Filter {
        self.ptr
    }

    fn from_raw(ptr: *mut ArcFlare_Filter) -> Result<Self> {
        if ptr.is_null() {
            Err(last_error())
        } else {
            Ok(Self { ptr })
        }
    }
}

impl Drop for OwnedCFilter {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { arcflare_filter_free(self.ptr) };
        }
    }
}

fn c_str(s: &str, label: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::C(format!("{label} contains null byte")))
}

impl Filter {
    pub(crate) fn to_c(&self) -> Result<OwnedCFilter> {
        match self {
            Self::And(l, r) => {
                let cl = l.to_c()?;
                let cr = r.to_c()?;
                OwnedCFilter::from_raw(unsafe { arcflare_filter_and(cl.as_ptr(), cr.as_ptr()) })
            }
            Self::Or(l, r) => {
                let cl = l.to_c()?;
                let cr = r.to_c()?;
                OwnedCFilter::from_raw(unsafe { arcflare_filter_or(cl.as_ptr(), cr.as_ptr()) })
            }
            Self::Not(inner) => {
                let ci = inner.to_c()?;
                OwnedCFilter::from_raw(unsafe { arcflare_filter_not(ci.as_ptr()) })
            }
            Self::Eq { field, val } => {
                let cf = c_str(field, "field")?;
                let ptr = match val {
                    FilterValue::Int(v) => unsafe { arcflare_filter_eq_int(cf.as_ptr(), *v) },
                    FilterValue::Float(v) => unsafe { arcflare_filter_eq_double(cf.as_ptr(), *v) },
                    FilterValue::Str(s) => {
                        let cs = c_str(s, "value")?;
                        unsafe { arcflare_filter_eq_str(cf.as_ptr(), cs.as_ptr()) }
                    }
                };
                OwnedCFilter::from_raw(ptr)
            }
            Self::Ne { field, val } => {
                let cf = c_str(field, "field")?;
                let ptr = match val {
                    FilterValue::Int(v) => unsafe { arcflare_filter_ne_int(cf.as_ptr(), *v) },
                    FilterValue::Float(v) => unsafe { arcflare_filter_ne_double(cf.as_ptr(), *v) },
                    FilterValue::Str(s) => {
                        let cs = c_str(s, "value")?;
                        unsafe { arcflare_filter_ne_str(cf.as_ptr(), cs.as_ptr()) }
                    }
                };
                OwnedCFilter::from_raw(ptr)
            }
            Self::Lt { field, val } => {
                let cf = c_str(field, "field")?;
                let ptr = match val {
                    FilterValue::Int(v) => unsafe { arcflare_filter_lt_int(cf.as_ptr(), *v) },
                    FilterValue::Float(v) => unsafe { arcflare_filter_lt_double(cf.as_ptr(), *v) },
                    FilterValue::Str(_) => {
                        return Err(Error::C(
                            "range filter lt is not supported on strings".into(),
                        ))
                    }
                };
                OwnedCFilter::from_raw(ptr)
            }
            Self::Le { field, val } => {
                let cf = c_str(field, "field")?;
                let ptr = match val {
                    FilterValue::Int(v) => unsafe { arcflare_filter_le_int(cf.as_ptr(), *v) },
                    FilterValue::Float(v) => unsafe { arcflare_filter_le_double(cf.as_ptr(), *v) },
                    FilterValue::Str(_) => {
                        return Err(Error::C(
                            "range filter le is not supported on strings".into(),
                        ))
                    }
                };
                OwnedCFilter::from_raw(ptr)
            }
            Self::Gt { field, val } => {
                let cf = c_str(field, "field")?;
                let ptr = match val {
                    FilterValue::Int(v) => unsafe { arcflare_filter_gt_int(cf.as_ptr(), *v) },
                    FilterValue::Float(v) => unsafe { arcflare_filter_gt_double(cf.as_ptr(), *v) },
                    FilterValue::Str(_) => {
                        return Err(Error::C(
                            "range filter gt is not supported on strings".into(),
                        ))
                    }
                };
                OwnedCFilter::from_raw(ptr)
            }
            Self::Ge { field, val } => {
                let cf = c_str(field, "field")?;
                let ptr = match val {
                    FilterValue::Int(v) => unsafe { arcflare_filter_ge_int(cf.as_ptr(), *v) },
                    FilterValue::Float(v) => unsafe { arcflare_filter_ge_double(cf.as_ptr(), *v) },
                    FilterValue::Str(_) => {
                        return Err(Error::C(
                            "range filter ge is not supported on strings".into(),
                        ))
                    }
                };
                OwnedCFilter::from_raw(ptr)
            }
            Self::Between { field, lo, hi } => {
                let cf = c_str(field, "field")?;
                let ptr = match (lo, hi) {
                    (FilterValue::Int(a), FilterValue::Int(b)) => unsafe {
                        arcflare_filter_between_int(cf.as_ptr(), *a, *b)
                    },
                    (FilterValue::Int(a), FilterValue::Float(b)) => unsafe {
                        arcflare_filter_between_double(cf.as_ptr(), *a as f64, *b)
                    },
                    (FilterValue::Float(a), FilterValue::Int(b)) => unsafe {
                        arcflare_filter_between_double(cf.as_ptr(), *a, *b as f64)
                    },
                    (FilterValue::Float(a), FilterValue::Float(b)) => unsafe {
                        arcflare_filter_between_double(cf.as_ptr(), *a, *b)
                    },
                    _ => {
                        return Err(Error::C("between filter requires numeric bounds".into()));
                    }
                };
                OwnedCFilter::from_raw(ptr)
            }
            Self::In { field, vals } => {
                let cf = c_str(field, "field")?;
                if vals.is_empty() {
                    return OwnedCFilter::from_raw(unsafe {
                        arcflare_filter_in_int(cf.as_ptr(), std::ptr::null(), 0)
                    });
                }
                match &vals[0] {
                    FilterValue::Int(_) => {
                        let mut arr = Vec::with_capacity(vals.len());
                        for v in vals {
                            match v {
                                FilterValue::Int(x) => arr.push(*x),
                                _ => {
                                    return Err(Error::C("mixed types in Filter::in_values".into()))
                                }
                            }
                        }
                        OwnedCFilter::from_raw(unsafe {
                            arcflare_filter_in_int(cf.as_ptr(), arr.as_ptr(), arr.len())
                        })
                    }
                    FilterValue::Float(_) => {
                        let mut arr = Vec::with_capacity(vals.len());
                        for v in vals {
                            match v {
                                FilterValue::Float(x) => arr.push(*x),
                                _ => {
                                    return Err(Error::C("mixed types in Filter::in_values".into()))
                                }
                            }
                        }
                        OwnedCFilter::from_raw(unsafe {
                            arcflare_filter_in_double(cf.as_ptr(), arr.as_ptr(), arr.len())
                        })
                    }
                    FilterValue::Str(_) => {
                        let mut cstrings = Vec::with_capacity(vals.len());
                        for v in vals {
                            match v {
                                FilterValue::Str(s) => cstrings.push(c_str(s, "value")?),
                                _ => {
                                    return Err(Error::C("mixed types in Filter::in_values".into()))
                                }
                            }
                        }
                        let ptrs: Vec<*const std::os::raw::c_char> =
                            cstrings.iter().map(|s| s.as_ptr()).collect();
                        OwnedCFilter::from_raw(unsafe {
                            arcflare_filter_in_str(cf.as_ptr(), ptrs.as_ptr(), ptrs.len())
                        })
                    }
                }
            }
        }
    }
}
